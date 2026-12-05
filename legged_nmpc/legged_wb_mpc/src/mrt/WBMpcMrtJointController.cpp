/******************************************************************************
Copyright (c) 2026, Nicholas Palomo. All rights reserved.
Copyright (c) 2025, Manuel Yves Galliker. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
******************************************************************************/

#include "pinocchio/fwd.hpp"  // forward declarations must be included first.

#include "legged_wb_mpc/mrt/WBMpcMrtJointController.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "ocs2_core/Dimensions.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/manifold/StateManifold.h"
#include "ocs2_core/reference/TargetTrajectories.h"
#include "ocs2_mpc/MPC_BASE.h"
#include "ocs2_mpc/MPC_MRT_Interface.h"
#include "ocs2_mpc/SystemObservation.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"

#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/StateManifoldFactory.h"
#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/mrt/InProcessMpcLink.h"
#include "legged_common_mpc/mrt/JointActionAccess.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/JointPdGainsSource.h"
#include "legged_common_mpc/mrt/MpcLink.h"
#include "legged_common_mpc/mrt/MrtJointControllerCore.h"
#include "legged_common_mpc/orientation/BaseOrientation.h"
#include "legged_common_mpc/pinocchio_model/DynamicsHelperFunctions.h"
#include "legged_common_mpc/pinocchio_model/RealtimeRigidBodyDynamics.h"
#include "legged_wb_mpc/common/WBAccelMpcRobotModel.h"
#include "legged_wb_mpc/mrt/WBMpcResetTarget.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

namespace {

/** The class name the events include. */
constexpr char kControllerName[] = "WBMpcMrtJointController";

/** The link of an MPC in this process, as the in-process overload makes it. */
MpcLinkFactory inProcessMpcLinkFactory(
    MPC_BASE& mpc,
    MPC_MRT_Interface::SolverObservationObserver solverObservationObserver,
    scalar_t mpcDesiredFrequency) {
  InProcessMpcLink::Config config;
  config.mpcDesiredFrequency = mpcDesiredFrequency;
  config.solverThreadName = "WB MPC Solver Thread";
  config.solverObservationObserver = std::move(solverObservationObserver);
  return InProcessMpcLink::factory(mpc, std::move(config));
}

}  // namespace

absl::StatusOr<std::unique_ptr<WBMpcMrtJointController>>
WBMpcMrtJointController::Create(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    MPC_BASE& mpc,
    MPC_MRT_Interface::SolverObservationObserver solverObservationObserver,
    PinocchioInterface pinocchioInterface,
    scalar_t mpcDesiredFrequency,
    absl::string_view pdGainsFile) {
  return Create(
      robotDescription, modelSettings,
      inProcessMpcLinkFactory(mpc, std::move(solverObservationObserver),
                              mpcDesiredFrequency),
      std::move(pinocchioInterface), pdGainsFile);
}

absl::StatusOr<std::unique_ptr<WBMpcMrtJointController>>
WBMpcMrtJointController::Create(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    const MpcLinkFactory& mpcLinkFactory,
    PinocchioInterface pinocchioInterface,
    absl::string_view pdGainsFile) {
  // The joints the control cycle indexes without a check: refused here, by
  // name, rather than by the constructor's check.
  RETURN_IF_ERROR(
      robotDescription.findJointIndices(modelSettings.mpcModelJointNames)
          .status());
  RETURN_IF_ERROR(
      robotDescription.findJointIndices(modelSettings.fixedJointNames)
          .status());
  // The contact frames the inverse dynamics of a policy applies its contact
  // wrenches at, every contact of the set, which it then reads unchecked.
  RETURN_IF_ERROR(checkContactFramesExist(pinocchioInterface.getModel(),
                                          modelSettings.contactNames));
  ASSIGN_OR_RETURN(JointPdGainsSource::Initial initialPdGains,
                   JointPdGainsSource::loadInitial(kControllerName, pdGainsFile,
                                                   modelSettings));
  // The manifold of the state the controller writes and the policy acts on,
  // which the evaluator retains.
  const WBAccelMpcRobotModel<scalar_t> mpcRobotModel(modelSettings);
  ASSIGN_OR_RETURN(std::shared_ptr<const StateManifold> stateManifold,
                   stateManifoldOf(mpcRobotModel));
  // The gravity torques and the inverse dynamics of the control cycle, on a
  // FreeFlyer twin of the model.
  ASSIGN_OR_RETURN(std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics,
                   RealtimeRigidBodyDynamics::Create(
                       pinocchioInterface.getModel(),
                       getContactFrameIndexArray<scalar_t>(pinocchioInterface,
                                                           mpcRobotModel)));
  std::unique_ptr<WBMpcMrtJointController> controller =
      absl::WrapUnique(new WBMpcMrtJointController(
          robotDescription, modelSettings, mpcRobotModel, mpcLinkFactory,
          std::move(pinocchioInterface), std::string(pdGainsFile),
          std::move(initialPdGains), std::move(stateManifold),
          std::move(rigidBodyDynamics)));
  RETURN_IF_ERROR(controller->core_.checkMpcLink());
  return controller;
}

WBMpcMrtJointController::WBMpcMrtJointController(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    const WBAccelMpcRobotModel<scalar_t>& mpcRobotModel,
    const MpcLinkFactory& mpcLinkFactory,
    PinocchioInterface pinocchioInterface,
    std::string pdGainsFile,
    JointPdGainsSource::Initial initialPdGains,
    std::shared_ptr<const StateManifold> stateManifold,
    std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics)
    : core_(robotDescription,
            modelSettings,
            MrtJointControllerCore::Parts{
                .controllerName = kControllerName,
                .mpcLink = mpcLinkFactory(
                    [this](const SystemObservation& observation) {
                      return currentObservationToResetTrajectory(observation);
                    }),
                .measurementModel = &mpcRobotModel,
                .policyStateDim = mpcRobotModel.getStateDim(),
                .policyInputDim = mpcRobotModel.getInputDim(),
                .stateManifold = std::move(stateManifold),
                .rigidBodyDynamics = std::move(rigidBodyDynamics),
                .robotWeight = computeRobotWeight(pinocchioInterface),
                .pdGainsFile = std::move(pdGainsFile),
                .initialPdGains = std::move(initialPdGains)}),
      pinocchioInterface_(std::move(pinocchioInterface)),
      mpcRobotModel_(modelSettings) {
  // The control thread's workspaces, at the sizes it writes them with.
  const size_t numMpcJoints = core_.mpcJointIndices().size();
  mpcJointPositions_ = vector_t::Zero(numMpcJoints);
  mpcJointVelocities_ = vector_t::Zero(numMpcJoints);
  policyCoordinates_ = vector_t::Zero(mpcRobotModel_.getConfigurationDim());
  wrenchContactsEwrtWorld_.assign(modelSettings.numContacts(),
                                  vector6_t::Zero());
}

WBMpcMrtJointController::~WBMpcMrtJointController() {
  // Stop the solver before anything its reset target reads is destroyed.
  core_.stopMpcLink();
}

void WBMpcMrtJointController::computeJointControlAction(
    scalar_t /*time*/,
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  core_.computeJointControlAction(robotState, robotJointAction, *this);
}

void WBMpcMrtJointController::writeMpcObservation(
    const ::robot::model::RobotState& robotState,
    SystemObservation& observation) {
  // The whole-body state is [q, v] (WBAccelMpcRobotModel), written in place by
  // the robot model's measurement helpers: q of the measured base pose and
  // joint positions, v of the base velocities the robot measures in the base
  // frame and of the joint velocities.
  const quaternion_t quatBaseRtWorld = robotState.getQuatBaseRtWorld();
  robotState.getJointPositions(core_.mpcJointIndices(), mpcJointPositions_);
  robotState.getJointVelocities(core_.mpcJointIndices(), mpcJointVelocities_);
  mpcRobotModel_.fillGeneralizedCoordinatesFromMeasurement(
      robotState.getPosBaseRtWorldEwrtWorld(), quatBaseRtWorld.coeffs(),
      mpcJointPositions_,
      observation.state.head(mpcRobotModel_.getConfigurationDim()));
  mpcRobotModel_.fillGeneralizedVelocitiesFromMeasurement(
      quatBaseRtWorld.coeffs(), robotState.getLinvelBaseRtWorldEwrtBase(),
      robotState.getAngvelBaseRtWorldEwrtBase(), mpcJointVelocities_,
      observation.state.tail(mpcRobotModel_.getVelocityDim()));
  observation.input = vector_t::Zero(mpcRobotModel_.getInputDim());
}

void WBMpcMrtJointController::fillPolicyAction(
    const vector_t& mpcPolicyState,
    const vector_t& mpcPolicyInput,
    const ::robot::model::RobotState& /*robotState*/,
    ::robot::model::RobotJointAction& robotJointAction) {
  // The policy includes a wrench wherever its own schedule expects contact.
  // Whether a contact can actually transmit it is decided by the measured
  // contact state of this cycle, not by the plan: the wrench of a contact that
  // is not touching is dropped, and after touch-down it is debounced and ramped
  // in as configured (ContactWrenchGate). World-frame wrenches for the
  // LOCAL_WORLD_ALIGNED Jacobians; the whole-body input stores them as they
  // are (fixed-size copies into the preallocated wrenchContactsEwrtWorld_).
  for (size_t i = 0; i < wrenchContactsEwrtWorld_.size(); ++i) {
    wrenchContactsEwrtWorld_[i] = mpcRobotModel_.getWrenchContactEwrtWorld(
        mpcPolicyState, mpcPolicyInput, /*contactIndex=*/i);
  }
  core_.gateContactWrenches(wrenchContactsEwrtWorld_);
  // The inverse dynamics of the planned state [q, v] and joint accelerations,
  // on views of the policy's state and input and on preallocated workspaces: q
  // with its quaternion safely normalized, as getGeneralizedCoordinates()
  // returns it.
  const Eigen::Index velocityDim =
      static_cast<Eigen::Index>(mpcRobotModel_.getVelocityDim());
  const Eigen::Index jointDim =
      static_cast<Eigen::Index>(mpcRobotModel_.getJointDim());
  fillPolicyCoordinates(mpcPolicyState);
  const vector_t& mpcJointTorques =
      core_.rigidBodyDynamics().freeBaseJointTorques(
          policyCoordinates_, mpcPolicyState.tail(velocityDim),
          mpcPolicyInput.tail(jointDim), wrenchContactsEwrtWorld_);
  // [q, v]: the joint angles follow the base pose in q, the joint velocities
  // end v.
  const Eigen::Index jointStart =
      static_cast<Eigen::Index>(mpcRobotModel_.getJointStartindex());
  const JointPdGains& gains = core_.getPdGains();
  const std::vector<size_t>& mpcJointIndices = core_.mpcJointIndices();
  for (size_t i = 0; i < mpcJointIndices.size(); ++i) {
    const Eigen::Index joint = static_cast<Eigen::Index>(i);
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, mpcJointIndices[i]);
    action.q_des = mpcPolicyState[jointStart + joint];
    action.qd_des = mpcPolicyState[mpcPolicyState.size() - jointDim + joint];
    action.kp = gains.mpcJointKp[i];
    action.kd = gains.mpcJointKd[i];
    action.feed_forward_effort =
        core_.clampedMpcJointFeedforward(i, mpcJointTorques[joint]);
  }
}

void WBMpcMrtJointController::fillPolicyCoordinates(const vector_t& state) {
  const Eigen::Index configurationDim =
      static_cast<Eigen::Index>(mpcRobotModel_.getConfigurationDim());
  const Eigen::Index orientationStart =
      static_cast<Eigen::Index>(mpcRobotModel_.getBaseOrientationStartIndex());
  policyCoordinates_ = state.head(configurationDim);
  policyCoordinates_.segment<kQuaternionCoefficients>(orientationStart) =
      safelyNormalizedQuaternion(
          vector4_t(state.segment<kQuaternionCoefficients>(orientationStart)));
}

void WBMpcMrtJointController::fillWeightCompensationAction(
    const ::robot::model::RobotState& robotState,
    vector_t& mpcPolicyState,
    vector_t& mpcPolicyInput,
    ::robot::model::RobotJointAction& robotJointAction) {
  // The weight-compensating input around the current state
  // (weightCompensatingInput(), into the workspace): the weight shared evenly
  // by the contacts measured in contact, as vertical world-frame forces. With
  // none (the robot hangs on the gantry) no contact force is compensated and
  // the feedforward is the gravity and Coriolis term of the free legs, the base
  // being held (computeBaseHeldJointTorques(); the free-base inverse dynamics
  // would let the base fall freely).
  mpcPolicyState = core_.getCurrentObservation().state;
  mpcPolicyInput.setZero();
  const ContactMask& measuredContactFlags = core_.getMeasuredContactFlags();
  const size_t numActiveContacts = measuredContactFlags.numActive();
  for (size_t i = 0; i < wrenchContactsEwrtWorld_.size(); ++i) {
    if (numActiveContacts > 0 && measuredContactFlags[i]) {
      mpcRobotModel_.setForceContactEwrtParam(
          mpcPolicyInput,
          vector3_t(
              0.0, 0.0,
              core_.robotWeight() / static_cast<scalar_t>(numActiveContacts)),
          i);
    }
    wrenchContactsEwrtWorld_[i] = mpcRobotModel_.getWrenchContactEwrtWorld(
        mpcPolicyState, mpcPolicyInput, i);
  }
  core_.setLatestPolicyInput(mpcPolicyInput);
  fillPolicyCoordinates(mpcPolicyState);
  const Eigen::Index velocityDim =
      static_cast<Eigen::Index>(mpcRobotModel_.getVelocityDim());
  const Eigen::Index jointDim =
      static_cast<Eigen::Index>(mpcRobotModel_.getJointDim());
  const vector_t& weightCompensatingJointTorques =
      core_.rigidBodyDynamics().heldBaseJointTorques(
          policyCoordinates_, mpcPolicyState.tail(velocityDim),
          mpcPolicyInput.tail(jointDim), wrenchContactsEwrtWorld_);

  const JointPdGains& gains = core_.getPdGains();
  const std::vector<size_t>& mpcJointIndices = core_.mpcJointIndices();
  for (size_t i = 0; i < mpcJointIndices.size(); ++i) {
    const size_t index = mpcJointIndices[i];
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, index);
    action.q_des = robotState.getJointPosition(index);
    action.qd_des = 0.0;
    action.kp = gains.mpcJointKp[i];
    action.kd = gains.mpcJointKd[i];
    action.feed_forward_effort = core_.clampedMpcJointFeedforward(
        i, weightCompensatingJointTorques[static_cast<Eigen::Index>(i)]);
  }
}

TargetTrajectories WBMpcMrtJointController::currentObservationToResetTrajectory(
    const SystemObservation& currentObservation) {
  // The one definition of the reset target, which the MPC node serves its
  // resets from as well.
  const TargetTrajectories resetTargetTrajectories =
      wbMpcResetTargetTrajectories(currentObservation, mpcRobotModel_,
                                   pinocchioInterface_);

  if (core_.isMpcHealthy()) {
    LOG(INFO) << "Resetting MPC to current state: base pose "
              << mpcRobotModel_
                     .getPoseeulerzyxBaseRtWorld(
                         resetTargetTrajectories.stateTrajectory.front())
                     .transpose();
  }
  return resetTargetTrajectories;
}

}  // namespace ocs2::legged
