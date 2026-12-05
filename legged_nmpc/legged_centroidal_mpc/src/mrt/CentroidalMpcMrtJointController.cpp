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

#include "pinocchio/fwd.hpp"

#include "legged_centroidal_mpc/mrt/CentroidalMpcMrtJointController.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "ocs2_centroidal_model/AccessHelperFunctions.h"
#include "ocs2_centroidal_model/CentroidalModelInfo.h"
#include "ocs2_centroidal_model/ModelHelperFunctions.h"
#include "ocs2_core/Dimensions.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/manifold/StateManifold.h"
#include "ocs2_core/manifold/UnitQuaternionMath.h"
#include "ocs2_core/reference/TargetTrajectories.h"
#include "ocs2_mpc/MPC_BASE.h"
#include "ocs2_mpc/MPC_MRT_Interface.h"
#include "ocs2_mpc/SystemObservation.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"

#include "legged_centroidal_mpc/common/CentroidalMpcRobotModel.h"
#include "legged_centroidal_mpc/mrt/CentroidalMpcResetTarget.h"
#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"
#include "legged_common_mpc/common/StateManifoldFactory.h"
#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact/RollingContact.h"
#include "legged_common_mpc/mrt/ControllerEvent.h"
#include "legged_common_mpc/mrt/InProcessMpcLink.h"
#include "legged_common_mpc/mrt/JointActionAccess.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/JointPdGainsSource.h"
#include "legged_common_mpc/mrt/MpcLink.h"
#include "legged_common_mpc/mrt/MrtJointControllerCore.h"
#include "legged_common_mpc/pinocchio_model/DynamicsHelperFunctions.h"
#include "legged_common_mpc/pinocchio_model/RealtimeRigidBodyDynamics.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

namespace {

/** The class name recorded in events. */
constexpr char kControllerName[] = "CentroidalMpcMrtJointController";

/** The model whose input layout the policies have: `effectiveMpcRobotModel`,
 * or `mpcRobotModel` when there is none. */
const MpcRobotModelBase<scalar_t>& effectiveModelOf(
    const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
    const MpcRobotModelBase<scalar_t>* absl_nullable effectiveMpcRobotModel) {
  if (effectiveMpcRobotModel != nullptr) return *effectiveMpcRobotModel;
  return mpcRobotModel;
}

}  // namespace

absl::StatusOr<std::unique_ptr<CentroidalMpcMrtJointController>>
CentroidalMpcMrtJointController::Create(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
    MPC_BASE& mpc,
    MPC_MRT_Interface::SolverObservationObserver solverObservationObserver,
    PinocchioInterface pinocchioInterface,
    scalar_t mpcDesiredFrequency,
    absl::string_view pdGainsFile,
    const MpcRobotModelBase<scalar_t>* absl_nullable effectiveMpcRobotModel) {
  InProcessMpcLink::Config linkConfig;
  linkConfig.mpcDesiredFrequency = mpcDesiredFrequency;
  linkConfig.solverThreadName = "Centroidal MPC Solver Thread";
  linkConfig.solverObservationObserver = std::move(solverObservationObserver);
  return Create(robotDescription, modelSettings, mpcRobotModel,
                InProcessMpcLink::factory(mpc, std::move(linkConfig)),
                std::move(pinocchioInterface), pdGainsFile,
                effectiveMpcRobotModel);
}

absl::StatusOr<std::unique_ptr<CentroidalMpcMrtJointController>>
CentroidalMpcMrtJointController::Create(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
    const MpcLinkFactory& mpcLinkFactory,
    PinocchioInterface pinocchioInterface,
    absl::string_view pdGainsFile,
    const MpcRobotModelBase<scalar_t>* absl_nullable effectiveMpcRobotModel) {
  // The joints the control cycle indexes without a check: refused here, by
  // name, rather than by the constructor's check.
  RETURN_IF_ERROR(
      robotDescription.findJointIndices(modelSettings.mpcModelJointNames)
          .status());
  RETURN_IF_ERROR(
      robotDescription.findJointIndices(modelSettings.fixedJointNames)
          .status());
  ASSIGN_OR_RETURN(JointPdGainsSource::Initial initialPdGains,
                   JointPdGainsSource::loadInitial(kControllerName, pdGainsFile,
                                                   modelSettings));
  // The manifold of the state the controller writes and the policy acts on,
  // which the evaluator retains. The basis-input decorator keeps the wrapped
  // model's state, so the manifold is the same for both.
  ASSIGN_OR_RETURN(std::shared_ptr<const StateManifold> stateManifold,
                   stateManifoldOf(mpcRobotModel));
  // The rigid-body dynamics of the control cycle, on a FreeFlyer twin of the
  // model, at the sole frames it then reads unchecked.
  RETURN_IF_ERROR(checkContactFramesExist(pinocchioInterface.getModel(),
                                          modelSettings.contactNames));
  ASSIGN_OR_RETURN(std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics,
                   RealtimeRigidBodyDynamics::Create(
                       pinocchioInterface.getModel(),
                       getContactFrameIndexArray<scalar_t>(pinocchioInterface,
                                                           mpcRobotModel)));
  std::unique_ptr<CentroidalMpcMrtJointController> controller =
      absl::WrapUnique(new CentroidalMpcMrtJointController(
          robotDescription, modelSettings, mpcRobotModel, mpcLinkFactory,
          std::move(pinocchioInterface), std::string(pdGainsFile),
          effectiveModelOf(mpcRobotModel, effectiveMpcRobotModel),
          std::move(initialPdGains), std::move(stateManifold),
          std::move(rigidBodyDynamics)));
  RETURN_IF_ERROR(controller->core_.checkMpcLink());
  return controller;
}

CentroidalMpcMrtJointController::CentroidalMpcMrtJointController(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
    const MpcLinkFactory& mpcLinkFactory,
    PinocchioInterface pinocchioInterface,
    std::string pdGainsFile,
    const MpcRobotModelBase<scalar_t>& effectiveMpcRobotModel,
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
                .policyStateDim = effectiveMpcRobotModel.getStateDim(),
                .policyInputDim = effectiveMpcRobotModel.getInputDim(),
                .stateManifold = std::move(stateManifold),
                .rigidBodyDynamics = std::move(rigidBodyDynamics),
                .robotWeight = computeRobotWeight(pinocchioInterface),
                .pdGainsFile = std::move(pdGainsFile),
                .initialPdGains = std::move(initialPdGains)}),
      pinocchioInterface_(std::move(pinocchioInterface)),
      mpcRobotModelPtr_(mpcRobotModel.clone()),
      effectiveModelPtr_(effectiveMpcRobotModel.clone()) {
  const size_t numMpcJoints = core_.mpcJointIndices().size();
  // The control thread's workspaces, at the sizes it writes them with:
  // Pinocchio's configuration q (nq) and velocity v (nv), which the robot
  // model's measurement helpers fill.
  qPinocchio_ = vector_t::Zero(mpcRobotModelPtr_->getConfigurationDim());
  vPinocchio_ = vector_t::Zero(mpcRobotModelPtr_->getVelocityDim());
  mpcJointPositions_ = vector_t::Zero(numMpcJoints);
  mpcJointVelocities_ = vector_t::Zero(numMpcJoints);
  plannedCoordinates_ =
      vector_t::Zero(mpcRobotModelPtr_->getConfigurationDim());
  policyJointPositions_ = vector_t::Zero(effectiveModelPtr_->getJointDim());
  policyJointVelocities_ = vector_t::Zero(effectiveModelPtr_->getJointDim());
  zeroJointAccelerations_ = vector_t::Zero(effectiveModelPtr_->getJointDim());
  wrenchContactsEwrtWorld_.assign(modelSettings.numContacts(),
                                  vector6_t::Zero());
  // The wheel radius of each rolling contact, 0 for every other contact.
  rollingWheelRadii_.assign(modelSettings.numContacts(), /*value=*/0.0);
  for (size_t i = 0; i < modelSettings.numContacts(); ++i) {
    if (modelSettings.isRollingContact(i)) {
      rollingWheelRadii_[i] = modelSettings.wheelRadius(i);
    }
  }
}

CentroidalMpcMrtJointController::~CentroidalMpcMrtJointController() {
  // Stop the solver before anything its reset target reads is destroyed.
  core_.stopMpcLink();
}

void CentroidalMpcMrtJointController::computeJointControlAction(
    scalar_t /*time*/,
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  core_.computeJointControlAction(robotState, robotJointAction, *this);
}

void CentroidalMpcMrtJointController::applyRollingContactLeverArms() {
  // A rolling contact's frame is the wheel center (ModelSettings::PointContact)
  // while its force acts at the wheel's lowest point: the wrench at the frame
  // gains the moment (-r n) x f, whose component about the axle the wheel
  // joint's feedforward torque then includes (docs/rolling_contact/README.md).
  // A fixed point contact (radius 0) is left as it is.
  const vector3_t normalSurfaceEwrtWorld = normalTerrainEwrtWorld<scalar_t>();
  for (size_t i = 0; i < wrenchContactsEwrtWorld_.size(); ++i) {
    if (rollingWheelRadii_[i] > 0.0) {
      const vector3_t forceContactEwrtWorld =
          wrenchContactsEwrtWorld_[i].head<kForceDim>();
      wrenchContactsEwrtWorld_[i].tail<kTorqueDim>() = torqueWheelEwrtWorld(
          forceContactEwrtWorld, rollingWheelRadii_[i], normalSurfaceEwrtWorld);
    }
  }
}

void CentroidalMpcMrtJointController::updateMpcState(
    vector_t& mpcState, const ::robot::model::RobotState& robotState) {
  const CentroidalModelInfo& info = mpcRobotModelPtr_->getCentroidalModelInfo();
  // The measured base orientation, whose coefficients (x, y, z, w) the robot
  // model's measurement helpers read.
  const quaternion_t quatBaseRtWorld = robotState.getQuatBaseRtWorld();

  // Pinocchio's q and v of the measurement, into the workspaces at their sizes:
  // no allocation.
  robotState.getJointPositions(core_.mpcJointIndices(), mpcJointPositions_);
  mpcRobotModelPtr_->fillGeneralizedCoordinatesFromMeasurement(
      robotState.getPosBaseRtWorldEwrtWorld(), quatBaseRtWorld.coeffs(),
      mpcJointPositions_, qPinocchio_);
  robotState.getJointVelocities(core_.mpcJointIndices(), mpcJointVelocities_);
  mpcRobotModelPtr_->fillGeneralizedVelocitiesFromMeasurement(
      quatBaseRtWorld.coeffs(), robotState.getLinvelBaseRtWorldEwrtBase(),
      robotState.getAngvelBaseRtWorldEwrtBase(), mpcJointVelocities_,
      vPinocchio_);

  // h = A(q) v / m, A of updateCentroidalDynamics() for the model type, without
  // its allocations: the full robot's momentum (ccrba() on the twin) or the
  // single rigid body's, whose joint block is zero.
  if (info.centroidalModelType ==
      CentroidalModelType::SingleRigidBodyDynamics) {
    centroidal_model::getMnormCmomComRtWorldEwrtWorld(mpcState, info)
        .noalias() = getSingleRigidBodyBaseMomentumMatrix(info, qPinocchio_) *
                     vPinocchio_.head<centroidal_model::kBaseVelocityDim>() /
                     info.robotMass;
  } else {
    centroidal_model::getMnormCmomComRtWorldEwrtWorld(mpcState, info) =
        core_.rigidBodyDynamics().computeCmomComRtWorldEwrtWorld(qPinocchio_,
                                                                 vPinocchio_) /
        info.robotMass;
  }
  centroidal_model::getGeneralizedCoordinates(mpcState, info) = qPinocchio_;
}

void CentroidalMpcMrtJointController::writeMpcObservation(
    const ::robot::model::RobotState& robotState,
    SystemObservation& observation) {
  updateMpcState(observation.state, robotState);
  observation.input = vector_t::Zero(effectiveModelPtr_->getInputDim());
  // The contact block of the input differs between the wrench-space (6 per
  // foot) and basis-vector (numBasisPerFoot) layouts, so the joint velocities
  // are written through the effective model rather than by a fixed-offset
  // slice.
  robotState.getJointVelocities(core_.mpcJointIndices(), mpcJointVelocities_,
                                /*defaultValue=*/0.0);
  effectiveModelPtr_->setJointVelocities(observation.state, observation.input,
                                         mpcJointVelocities_);
}

void CentroidalMpcMrtJointController::fillPolicyAction(
    const vector_t& mpcPolicyState,
    const vector_t& mpcPolicyInput,
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  const SystemObservation& observation = core_.getCurrentObservation();
  const JointPdGains& gains = core_.getPdGains();
  // The feedforward below is the floating-base inverse dynamics at the
  // MEASURED state with zero joint acceleration (the centroidal input has
  // joint velocities, not accelerations) and the planned contact wrenches as
  // gated by the measured contact: tau_j = M_jb a_b + nle_j - (J^T W)_j with
  // a_b the base acceleration those wrenches produce
  // (RealtimeRigidBodyDynamics::freeBaseJointTorques(), computeJointTorques()
  // without its allocations, pinned against Pinocchio's RNEA by
  // testRealtimeRigidBodyDynamics).
  //
  // The planned joint angles and velocities (getJointAngles(),
  // getJointVelocities(): the state's and the input's joint blocks), into
  // workspaces, and the measured joint angles, the observation's.
  const Eigen::Index jointDim =
      static_cast<Eigen::Index>(effectiveModelPtr_->getJointDim());
  const Eigen::Index jointStart =
      static_cast<Eigen::Index>(effectiveModelPtr_->getJointStartindex());
  const Eigen::Index jointVelocitiesStart = static_cast<Eigen::Index>(
      effectiveModelPtr_->getJointVelocitiesStartindex());
  vector_t& mpc_q_j_des = policyJointPositions_;
  vector_t& mpc_qd_j_des = policyJointVelocities_;
  mpc_q_j_des = mpcPolicyState.segment(jointStart, jointDim);
  mpc_qd_j_des = mpcPolicyInput.segment(jointVelocitiesStart, jointDim);
  const Eigen::Ref<const vector_t> q_j =
      observation.state.segment(jointStart, jointDim);

  // Sanity check: detect divergence in MPC policy state to prevent violent
  // actuator thrashing
  scalar_t maxJointError = (mpc_q_j_des - q_j).cwiseAbs().maxCoeff();
  bool policyDiverged = !mpcPolicyState.allFinite() ||
                        !mpcPolicyInput.allFinite() ||
                        maxJointError > gains.maxPolicyJointError;
  if (policyDiverged) {
    // One reset per policy solved after the last one, and at most one per
    // kDivergenceResetInterval. This used to request a reset at every cycle:
    // the policy in use stays the diverged one until a post-reset policy
    // replaces it, so the check fired again at once, and every reset threw
    // away the solution that would have replaced it.
    const scalar_t time = observation.time;
    const bool intervalElapsed =
        lastDivergenceResetTime_ < 0.0 ||
        time - lastDivergenceResetTime_ >= kDivergenceResetInterval;
    if (core_.isPostResetPolicyActive() && intervalElapsed) {
      core_.postEvent(ControllerEventCode::kPolicyDiverged, maxJointError);
      // The solver alone: the schedule in execution stays. A full reset
      // restarted the gait in stance under a robot in mid-stride, which a
      // divergence while walking is likely to be, and the robot fell.
      core_.requestSolverReset();
      lastDivergenceResetTime_ = time;
    }
    for (int k = 0; k < mpc_q_j_des.size(); ++k) {
      mpc_q_j_des[k] = std::clamp(
          mpc_q_j_des[k], q_j[k] - gains.divergedPolicyJointTargetBound,
          q_j[k] + gains.divergedPolicyJointTargetBound);
    }
    mpc_qd_j_des.setZero();
  }

  // Feedforward joint acceleration is set to zero (zeroJointAccelerations_)
  // so feedforward torques act as pure dynamic cancellation (gravity,
  // Coriolis, and contact forces) and do not fight actuator PD loops.

  // The inverse dynamics projects the wrenches with LOCAL_WORLD_ALIGNED
  // Jacobians, so it needs WORLD-frame wrenches. With basis-vector inputs the
  // input-only accessor returns the LOCAL contact-frame wrench B*lambda; the
  // world-frame accessor rotates it with the contact frame orientation of the
  // planned state, which is the orientation the OCP dynamics used when it
  // chose lambda. A non-finite policy state (divergence) would poison the
  // rotation, so fall back to the measured state in that case. The contact
  // frames' orientations are read off the twin's kinematics at that state's
  // generalized coordinates (getGeneralizedCoordinates(): its quaternion
  // safely normalized), which the measured state's are.
  const vector_t& contactFrameState =
      mpcPolicyState.allFinite() ? mpcPolicyState : observation.state;
  fillPlannedCoordinates(contactFrameState);
  RealtimeRigidBodyDynamics& rigidBodyDynamics = core_.rigidBodyDynamics();
  const ContactArray<matrix3_t>& rotmatContactsRtWorld =
      rigidBodyDynamics.computeRotmatContactsRtWorld(plannedCoordinates_);
  // The policy includes a wrench wherever its own schedule expects contact.
  // Whether a contact can actually transmit it is decided by the measured
  // contact state of this cycle, not by the plan: the wrench of a contact
  // that is not touching is dropped, and after touch-down it is debounced
  // and ramped in as configured (ContactWrenchGate). Every contact of the
  // set, in contact order: a point contact's wrench has a zero moment.
  for (size_t i = 0; i < wrenchContactsEwrtWorld_.size(); ++i) {
    wrenchContactsEwrtWorld_[i] = effectiveModelPtr_->getWrenchContactEwrtWorld(
        mpcPolicyInput, rotmatContactsRtWorld[i], /*contactIndex=*/i);
  }
  core_.gateContactWrenches(wrenchContactsEwrtWorld_);
  applyRollingContactLeverArms();

  // Evaluate inverse dynamics using measured robot state for physical
  // consistency: the measurement's q and v, of which the observation is made
  // (getGeneralizedCoordinates() and getGeneralizedVelocities() of the
  // observation give them back, the latter through the centroidal momentum).
  const vector_t& mpcJointTorques = rigidBodyDynamics.freeBaseJointTorques(
      qPinocchio_, vPinocchio_, zeroJointAccelerations_,
      wrenchContactsEwrtWorld_);

  // Gravity-comp fallback: use pure gravity compensation instead of full ID
  // torques (`wb_mpc_feedforward: "gravity_compensation"` in the task file),
  // to isolate ID issues.
  const vector_t& feedforwardJointTorques =
      useGravityCompFeedforward_ ? core_.computeGravityCompensation(robotState)
                                 : mpcJointTorques;

  const std::vector<size_t>& mpcJointIndices = core_.mpcJointIndices();
  for (size_t i = 0; i < mpcJointIndices.size(); ++i) {
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, mpcJointIndices[i]);
    action.q_des = mpc_q_j_des[i];
    action.qd_des = mpc_qd_j_des[i];
    action.kp = gains.mpcJointKp[i];
    action.kd = gains.mpcJointKd[i];
    action.feed_forward_effort =
        core_.clampedMpcJointFeedforward(i, feedforwardJointTorques[i]);
  }
  // The torques this decomposes into (the PD and the feedforward of every
  // joint, the planned and measured base) are in the telemetry (robot/state),
  // which the Rerun bridge plots: the control thread logs none of it.
}

void CentroidalMpcMrtJointController::fillWeightCompensationAction(
    const ::robot::model::RobotState& robotState,
    vector_t& /*mpcPolicyState*/,
    vector_t& /*mpcPolicyInput*/,
    ::robot::model::RobotJointAction& robotJointAction) {
  // Apply the weight-compensating wrenches around the current state: the
  // weight shared evenly by the contacts measured in contact, as vertical
  // world-frame forces (weightCompensatingInput(), whose wrenches these are,
  // and which the basis-vector input reproduces up to its non-negative
  // least-squares fit). With none (the robot hangs on the gantry) no contact
  // force is compensated and the feedforward is the gravity and Coriolis term
  // of the free legs, the base being held (heldBaseJointTorques(); the
  // free-base inverse dynamics would let the base fall freely).
  const ContactMask& measuredContactFlags = core_.getMeasuredContactFlags();
  const size_t numActiveContacts = measuredContactFlags.numActive();
  for (size_t i = 0; i < wrenchContactsEwrtWorld_.size(); ++i) {
    wrenchContactsEwrtWorld_[i].setZero();
    if (numActiveContacts > 0 && measuredContactFlags[i]) {
      wrenchContactsEwrtWorld_[i](kZAxisIndex) =
          core_.robotWeight() / static_cast<scalar_t>(numActiveContacts);
    }
  }
  applyRollingContactLeverArms();
  const vector_t& weightCompensatingJointTorques =
      core_.rigidBodyDynamics().heldBaseJointTorques(qPinocchio_, vPinocchio_,
                                                     zeroJointAccelerations_,
                                                     wrenchContactsEwrtWorld_);

  const JointPdGains& gains = core_.getPdGains();
  const std::vector<size_t>& mpcJointIndices = core_.mpcJointIndices();
  for (size_t i = 0; i < mpcJointIndices.size(); ++i) {
    const size_t index = mpcJointIndices[i];
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, index);
    // The nominal posture, or the measured one for a joint it has no entry
    // for.
    action.q_des = core_.nominalJointPosition(robotState, index);
    action.qd_des = 0.0;
    action.kp = gains.mpcJointKp[i];
    action.kd = gains.mpcJointKd[i];
    action.feed_forward_effort =
        core_.clampedMpcJointFeedforward(i, weightCompensatingJointTorques[i]);
  }
}

TargetTrajectories
CentroidalMpcMrtJointController::currentObservationToResetTrajectory(
    const SystemObservation& currentObservation) {
  // The one definition of the reset target, which the MPC node serves its
  // resets from as well.
  TargetTrajectories resetTargetTrajectories =
      centroidalMpcResetTargetTrajectories(
          currentObservation, mpcRobotModelPtr_->getCentroidalModelInfo(),
          *effectiveModelPtr_, pinocchioInterface_);

  if (core_.isMpcHealthy()) {
    const vector_t& targetState =
        resetTargetTrajectories.stateTrajectory.front();
    const vector_t& targetInput =
        resetTargetTrajectories.inputTrajectory.front();
    const vector3_t refPosBaseRtWorldEwrtWorld =
        effectiveModelPtr_->getPosBaseRtWorldEwrtWorld(targetState);
    LOG(INFO) << "[CentroidalMPC] Resetting MPC target trajectory. Base pos: "
              << refPosBaseRtWorldEwrtWorld.transpose()
              << " Base z: " << refPosBaseRtWorldEwrtWorld(kZAxisIndex)
              << " Input forces (world): "
              << effectiveModelPtr_
                     ->getForceContactEwrtWorld(targetState, targetInput,
                                                /*contactIndex=*/0)
                     .transpose()
              << " / "
              << effectiveModelPtr_
                     ->getForceContactEwrtWorld(targetState, targetInput,
                                                /*contactIndex=*/1)
                     .transpose();
  }
  return resetTargetTrajectories;
}

void CentroidalMpcMrtJointController::fillPlannedCoordinates(
    const vector_t& state) {
  const Eigen::Index configurationDim =
      static_cast<Eigen::Index>(mpcRobotModelPtr_->getConfigurationDim());
  const Eigen::Index baseStart =
      static_cast<Eigen::Index>(effectiveModelPtr_->getBaseStartindex());
  const Eigen::Index orientationStart = static_cast<Eigen::Index>(
      effectiveModelPtr_->getBaseOrientationStartIndex());
  plannedCoordinates_ = state.segment(baseStart, configurationDim);
  plannedCoordinates_.segment<kQuaternionCoefficients>(orientationStart -
                                                       baseStart) =
      quaternionSafeNormalize<scalar_t>(quaternion_coeffs_t<scalar_t>(
          state.segment<kQuaternionCoefficients>(orientationStart)));
}

}  // namespace ocs2::legged
