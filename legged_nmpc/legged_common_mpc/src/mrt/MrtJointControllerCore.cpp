/******************************************************************************
Copyright (c) 2026, Nicholas Palomo. All rights reserved.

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

#include "legged_common_mpc/mrt/MrtJointControllerCore.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ocs2_core/Types.h"
#include "ocs2_mpc/MRT_BASE.h"
#include "ocs2_mpc/SystemObservation.h"

#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc/gait/ModeScheduleSwitchTimes.h"
#include "legged_common_mpc/gait/MotionPhaseDefinition.h"
#include "legged_common_mpc/mrt/ControlMode.h"
#include "legged_common_mpc/mrt/ControllerEvent.h"
#include "legged_common_mpc/mrt/ControllerEventSink.h"
#include "legged_common_mpc/mrt/JointActionAccess.h"
#include "legged_common_mpc/mrt/JointActionBlend.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/LoggingControllerEventSink.h"
#include "legged_common_mpc/mrt/LookaheadPolicyEvaluator.h"
#include "legged_common_mpc/mrt/MpcLink.h"
#include "legged_common_mpc/mrt/MrtPolicyFormulation.h"
#include "legged_common_mpc/mrt/SafetyDecay.h"
#include "legged_mpc_ipc/MpcMessageConversions.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"
#include "robot_model/RobotStateContactEstimator.h"

namespace ocs2::legged {

namespace {

/** The fraction of their JOINT_PD position gain the joints outside the MPC keep
 * in GRAVITY_COMP. */
constexpr scalar_t kGravityCompOtherJointKpScale = 0.5;

}  // namespace

MrtJointControllerCore::MrtJointControllerCore(
    const ::robot::model::RobotDescription& robotDescription,
    const ModelSettings& modelSettings,
    Parts parts)
    : controllerName_(parts.controllerName),
      mpcLink_(std::move(parts.mpcLink)),
      pdGains_(parts.controllerName,
               std::move(parts.pdGainsFile),
               modelSettings,
               std::move(parts.initialPdGains)),
      contactEstimator_(
          std::make_shared<::robot::model::RobotStateContactEstimator>()),
      measuredContactFlags_(modelSettings.numContacts()),
      contactEstimateIntake_(parts.controllerName, modelSettings.numContacts()),
      contactWrenchGate_(modelSettings.numContacts()),
      estimatedContactFlags_(modelSettings.numContacts(), /*value=*/true),
      eventSink_(&LoggingControllerEventSink::instance()),
      measurementModel_(parts.measurementModel->clone()),
      mpcJointIndices_(
          robotDescription.getJointIndices(modelSettings.mpcModelJointNames)),
      otherJointIndices_(
          robotDescription.getJointIndices(modelSettings.fixedJointNames)),
      robotJointNames_(robotDescription.getJointNames()),
      latestPolicyInput_(vector_t::Zero(parts.policyInputDim)),
      stateManifold_(std::move(parts.stateManifold)),
      policyEvaluator_(ipc::ModelDimensions{.stateDim = parts.policyStateDim,
                                            .inputDim = parts.policyInputDim,
                                            .numModes = numModeNumbersOf(
                                                modelSettings.numContacts())},
                       stateManifold_.get()),
      mpcPolicyState_(vector_t::Zero(parts.policyStateDim)),
      mpcPolicyInput_(vector_t::Zero(parts.policyInputDim)),
      rigidBodyDynamics_(std::move(parts.rigidBodyDynamics)),
      robotWeight_(parts.robotWeight),
      gravityJointPositions_(vector_t::Zero(mpcJointIndices_.size())),
      gravityCoordinates_(
          vector_t::Zero(measurementModel_->getConfigurationDim())),
      holdAction_(robotDescription),
      safetyHoldMpcJointPositions_(vector_t::Zero(mpcJointIndices_.size())),
      safetyHoldOtherJointPositions_(
          vector_t::Zero(otherJointIndices_.size())) {
  // Once, here, what the control cycle then takes for granted
  // (jointActionUnchecked()): every joint it writes has an action in a
  // RobotJointAction of the robot description, as holdAction_ is one.
  checkJointIndices(robotDescription, mpcJointIndices_, controllerName_);
  checkJointIndices(robotDescription, otherJointIndices_, controllerName_);
  currentMpcObservation_.state = vector_t::Zero(parts.policyStateDim);
  currentMpcObservation_.input = vector_t::Zero(parts.policyInputDim);
  nominalJointPositions_.reserve(robotDescription.getNumJoints());
}

absl::Status MrtJointControllerCore::checkMpcLink() const {
  if (mpcLink_ == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "[", controllerName_, "] the MPC link factory made no link."));
  }
  return absl::OkStatus();
}

void MrtJointControllerCore::stopMpcLink() {
  if (mpcLink_ != nullptr) mpcLink_->stop();
}

void MrtJointControllerCore::startMpcThread(
    const ::robot::model::RobotState& initRobotState,
    MrtPolicyFormulation& formulation) {
  updateMpcObservation(initRobotState, formulation);
  // Set observation to MPC and start serving policies.
  mpcLink_->start(currentMpcObservation_);
}

void MrtJointControllerCore::updateMpcObservation(
    const ::robot::model::RobotState& robotState,
    MrtPolicyFormulation& formulation) {
  currentMpcObservation_.time = robotState.getTime();
  formulation.writeMpcObservation(robotState, currentMpcObservation_);
  // The measured contact state of this cycle: the observation mode of the MPC,
  // and the gate of the contact wrenches in the inverse dynamics.
  contactEstimator_->estimateContactFlags(robotState, estimatedContactFlags_);
  // An estimate without one flag per contact point is refused and the measured
  // contact state stays the last one; the first refusal of a run is reported
  // through the event sink (ContactEstimateIntake).
  contactEstimateIntake_.take(estimatedContactFlags_, measuredContactFlags_,
                              *eventSink_);
  currentMpcObservation_.mode = measuredContactFlags_.modeNumber();
  contactWrenchGate_.update(currentMpcObservation_.time, measuredContactFlags_);
}

void MrtJointControllerCore::computeJointControlAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction,
    MrtPolicyFormulation& formulation) {
  // The newest PD gains posted by setPdGains() or pollPdGainsFile(), parsed on
  // their callers' threads: a copy between preallocated vectors, without a
  // lock.
  pdGains_.receive();

  // The observation, in every mode, so that the solver keeps tracking the
  // robot and its clock. A clock that runs backwards leaves every plan and
  // every time-keyed action timed on the old clock; the supervisor requests
  // the reset, and the hold keeps the policies planned on the old clock away
  // from the robot.
  updateMpcObservation(robotState, formulation);
  const scalar_t time = currentMpcObservation_.time;
  const scalar_t clockRewind = mpcLink_->observeTime(time);
  if (clockRewind > 0.0) handleClockRewind(clockRewind, formulation);
  mpcLink_->setCurrentObservation(currentMpcObservation_);

  // The passive modes, independent of the model and the solver. They keep the
  // observation time current so that the policy lookahead is one control
  // cycle when WB_MPC resumes, not the clamp maximum after a long stay.
  if (control_mode::isPassive(controlMode_)) {
    fillPassiveAction(robotState, robotJointAction);
    previousObservationTime_ = time;
    return;
  }

  // WB_MPC. The policy in use counts as post-reset once it was solved after the
  // last reset the solver thread served and no reset is outstanding: the two
  // checks together are race-free (MpcResetSupervisor).
  mpcLink_->updatePolicy();
  reportPolicyUpdateLockContention();
  postResetPolicyActive_ =
      mpcLink_->isActivePolicyCurrent() && !mpcLink_->hasOutstandingReset();
  policyActivated_.store(postResetPolicyActive_);

  // A solver that keeps failing leaves a stale policy in use; the robot is held
  // with the JOINT_PD action instead, until a solve succeeds again and its
  // policy is ramped in like an entry.
  if (!mpcLink_->isHealthy() && !awaitingPostResetPolicy_.load()) {
    holdGravityComp_.store(false);
    entryBlendStartTime_.store(-1.0);
    awaitingPostResetPolicy_.store(true);
  }

  // Hand-over after a hold (setControlMode(), requestMpcResetAndHold()): the
  // previous mode's action is sent until a policy solved after the reset is in
  // use, and the ramp starts on the first cycle that runs on it.
  bool handedOverThisCycle = false;
  if (awaitingPostResetPolicy_.load()) {
    if (!postResetPolicyActive_ || !mpcLink_->isHealthy()) {
      fillHoldAction(robotState, robotJointAction);
      previousObservationTime_ = time;
      return;
    }
    awaitingPostResetPolicy_.store(false);
    entryBlendStartTime_.store(mpcEntryBlendTime_ > 0.0 ? time : -1.0);
    handedOverThisCycle = true;
  }

  if (fillMpcAction(robotState, handedOverThisCycle, robotJointAction,
                    formulation)) {
    // The joints outside the MPC hold the nominal posture as in JOINT_PD, so
    // that the hand-over between the modes does not move them.
    fillOtherJointsHold(robotState, /*kpScale=*/1.0, robotJointAction);
    applyEntryBlend(robotState, robotJointAction);
  }
  // For the next cycle's policy lookahead.
  previousObservationTime_ = time;
}

bool MrtJointControllerCore::fillMpcAction(
    const ::robot::model::RobotState& robotState,
    bool handedOverThisCycle,
    ::robot::model::RobotJointAction& robotJointAction,
    MrtPolicyFormulation& formulation) {
  if (!mpcLink_->initialPolicyReceived()) {
    if (!noPolicyReported_) {
      postEvent(ControllerEventCode::kNoPolicyWeightCompensation);
      noPolicyReported_ = true;
    }
    formulation.fillWeightCompensationAction(robotState, mpcPolicyState_,
                                             mpcPolicyInput_, robotJointAction);
    return true;
  }

  // The time since the previous cycle, clamped above zero (first call, time
  // resets) and short of an excessive lookahead.
  const scalar_t time = currentMpcObservation_.time;
  const scalar_t lookahead =
      std::clamp(time - previousObservationTime_, kMinPolicyLookahead,
                 kMaxPolicyLookahead);
  // The policy, without MRT_BASE::evaluatePolicy()'s heap allocations: the
  // plan, the joint targets and the feedforward one lookahead ahead (about the
  // control period the command is in force), the feedback where the
  // measurement is (LookaheadPolicyEvaluator). A policy the evaluator refuses
  // is not left to MRT_BASE::evaluatePolicy(), which allocates, logs and
  // aborts on a malformed policy: the robot is held as for a solver that keeps
  // failing (the entry's hold on the cycle that switched to the policy, the
  // JOINT_PD action otherwise) until a policy the evaluator takes is in use.
  size_t mpcPolicyMode = 0;
  const LookaheadPolicyEvaluator::Outcome outcome = policyEvaluator_.evaluate(
      mpcLink_->getPolicy(), time, lookahead, currentMpcObservation_.state,
      mpcPolicyState_, mpcPolicyInput_, mpcPolicyMode);
  if (outcome != LookaheadPolicyEvaluator::Outcome::kEvaluated) {
    if (!refusedPolicyReported_) {
      const PolicyRefusal refusal =
          outcome == LookaheadPolicyEvaluator::Outcome::kUnsupportedController
              ? PolicyRefusal::kUnsupportedController
              : PolicyRefusal::kMismatchedPolicy;
      postEvent(ControllerEventCode::kPolicyRefused,
                static_cast<scalar_t>(refusal));
      refusedPolicyReported_ = true;
    }
    if (!handedOverThisCycle) holdGravityComp_.store(false);
    entryBlendStartTime_.store(-1.0);
    awaitingPostResetPolicy_.store(true);
    fillHoldAction(robotState, robotJointAction);
    return false;
  }
  refusedPolicyReported_ = false;
  latestPolicyInput_ = mpcPolicyInput_;
  formulation.fillPolicyAction(mpcPolicyState_, mpcPolicyInput_, robotState,
                               robotJointAction);
  return true;
}

void MrtJointControllerCore::setControlMode(absl::string_view mode) {
  // Called every cycle; compared and assigned through string_views, so that
  // nothing is allocated (controlMode_ holds any mode name in its small-string
  // buffer).
  const absl::string_view newMode = mode;
  if (newMode == controlMode_) return;
  noPolicyReported_ = false;
  if (newMode == control_mode::kSafety) {
    // Arm the decay. The clock origin and the posture to hold are captured on
    // the first control cycle in the mode, where the observation time and a
    // RobotState are in hand. A pending hand-over into WB_MPC is abandoned:
    // SAFETY must not be held off waiting for a solver.
    safetyDecayStartTime_.reset();
    safetyDecayComplete_ = false;
    awaitingPostResetPolicy_.store(false);
    entryBlendStartTime_.store(-1.0);
  }
  if (control_mode::isPassive(controlMode_) && control_mode::isMpc(newMode)) {
    // The MPC starts again from the robot as it is now; a passive action is
    // held until a policy solved after that is in use. JOINT_PD and
    // GRAVITY_COMP are held as they are; ZERO_TORQUE (no posture hold) and
    // SAFETY (a hold that decays to zero torque) are held like JOINT_PD.
    requestMpcResetAndHold(
        /*holdGravityComp=*/controlMode_ == control_mode::kGravityComp);
  }
  controlMode_.assign(mode.data(), mode.size());
}

void MrtJointControllerCore::requestMpcResetAndHold(bool holdGravityComp) {
  // The hold is armed before the reset is requested, so that no cycle sees the
  // request without the hold.
  armHold(holdGravityComp);
  requestMpcReset();
}

void MrtJointControllerCore::armHold(bool holdGravityComp) {
  holdGravityComp_.store(holdGravityComp);
  entryBlendStartTime_.store(-1.0);
  awaitingPostResetPolicy_.store(true);
}

void MrtJointControllerCore::handleClockRewind(
    scalar_t rewind, MrtPolicyFormulation& formulation) {
  postEvent(ControllerEventCode::kClockRewind, rewind,
            currentMpcObservation_.time);
  // SAFETY keeps the time it has already decayed for: restarting its clock
  // would put the gains back to full authority. A rewind past the entry shifts
  // the start time below zero, which is a valid start time on the new clock.
  if (safetyDecayStartTime_.has_value()) *safetyDecayStartTime_ -= rewind;
  formulation.onClockRewind();
  previousObservationTime_ = currentMpcObservation_.time;
  // MpcResetSupervisor::observeTime() has requested the reset; the hold is all
  // that is left to arm.
  armHold(/*holdGravityComp=*/false);
}

void MrtJointControllerCore::setContactWrenchGateConfig(
    const ContactWrenchGate::Config& config) {
  if (contactWrenchGate_.setConfig(config)) {
    postEvent(ControllerEventCode::kContactWrenchGateChanged,
              config.debounceTime, config.rampTime);
  } else {
    postEvent(ControllerEventCode::kContactWrenchGateRefused,
              config.debounceTime, config.rampTime);
  }
}

void MrtJointControllerCore::setEventSink(
    ControllerEventSink* absl_nullable eventSink) {
  eventSink_ = eventSink != nullptr ? eventSink
                                    : &LoggingControllerEventSink::instance();
}

void MrtJointControllerCore::postEvent(ControllerEventCode code,
                                       scalar_t value0,
                                       scalar_t value1,
                                       absl::string_view text) {
  eventSink_->post(
      makeControllerEvent(code, controllerName_, value0, value1, text));
}

void MrtJointControllerCore::setContactEstimator(
    std::shared_ptr<::robot::model::ContactEstimator> contactEstimator) {
  contactEstimator_ =
      contactEstimator
          ? std::move(contactEstimator)
          : std::make_shared<::robot::model::RobotStateContactEstimator>();
  const absl::string_view name = contactEstimator_->getName();
  contactEstimateIntake_.resetEstimator(name);
  postEvent(ControllerEventCode::kContactEstimatorChanged, /*value0=*/0.0,
            /*value1=*/0.0, name);
}

const vector_t& MrtJointControllerCore::computeGravityCompensation(
    const ::robot::model::RobotState& robotState) {
  // Pinocchio's configuration q of the measurement, in the workspaces (sized by
  // the constructor).
  const quaternion_t quatBaseRtWorld = robotState.getQuatBaseRtWorld();
  robotState.getJointPositions(mpcJointIndices_, gravityJointPositions_);
  measurementModel_->fillGeneralizedCoordinatesFromMeasurement(
      robotState.getPosBaseRtWorldEwrtWorld(), quatBaseRtWorld.coeffs(),
      gravityJointPositions_, gravityCoordinates_);
  // The joint rows of g(q), nle(q, 0) of the model, without its allocations on
  // the composite root.
  return rigidBodyDynamics_->gravityJointTorques(gravityCoordinates_);
}

scalar_t MrtJointControllerCore::clampedMpcJointFeedforward(
    size_t mpcJoint, scalar_t jointTorque) const {
  const JointPdGains& gains = pdGains_.gains();
  return std::clamp(jointTorque, -gains.mpcJointTorqueLimit[mpcJoint],
                    gains.mpcJointTorqueLimit[mpcJoint]);
}

void MrtJointControllerCore::reportPolicyUpdateLockContention() {
  // Once per run of failed try-locks: the count rises by one per cycle while
  // the run lasts.
  const MRT_BASE& mrt = mpcLink_->mrt();
  if (mrt.getConsecutiveFailedPolicyUpdateLocks() ==
      MRT_BASE::kPolicyUpdateLockContentionThreshold + 1) {
    postEvent(
        ControllerEventCode::kPolicyUpdateLockContended,
        static_cast<scalar_t>(mrt.getConsecutiveFailedPolicyUpdateLocks()),
        static_cast<scalar_t>(mrt.getFailedPolicyUpdateLocks()));
  }
}

void MrtJointControllerCore::fillPassiveAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  if (controlMode_ == control_mode::kZeroJointTorque) {
    // Nothing is commanded, and nothing about the MPC is checked: the policy
    // is not executed, so neither a hold nor a divergence check has anything
    // to protect.
    fillZeroJointTorqueAction(robotState, robotJointAction);
  } else if (controlMode_ == control_mode::kJointPd) {
    fillJointPdAction(robotState, robotJointAction);
  } else if (controlMode_ == control_mode::kGravityComp) {
    fillGravityCompAction(robotState, robotJointAction);
  } else {
    // SAFETY: what runs when the model or the solver is the problem.
    fillSafetyAction(robotState, robotJointAction);
  }
}

void MrtJointControllerCore::fillZeroJointTorqueAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  const std::array<const std::vector<size_t>* absl_nonnull, kNumMrtJointGroups>
      jointGroups{&mpcJointIndices_, &otherJointIndices_};
  for (const std::vector<size_t>* absl_nonnull indices : jointGroups) {
    for (size_t index : *indices) {
      ::robot::model::JointAction& action =
          jointActionUnchecked(robotJointAction, index);
      action.q_des = robotState.getJointPosition(index);
      action.qd_des = 0.0;
      action.kp = 0.0;
      action.kd = 0.0;
      action.feed_forward_effort = 0.0;
    }
  }
}

void MrtJointControllerCore::fillJointPdAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  const vector_t& gravityJointTorques = computeGravityCompensation(robotState);
  const JointPdGains& gains = pdGains_.gains();
  for (size_t i = 0; i < mpcJointIndices_.size(); ++i) {
    const size_t index = mpcJointIndices_[i];
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, index);
    action.q_des = nominalJointPosition(robotState, index);
    action.qd_des = 0.0;
    action.kp = gains.mpcJointKp[i];
    action.kd = gains.mpcJointKd[i];
    action.feed_forward_effort =
        clampedMpcJointFeedforward(i, gravityJointTorques[i]);
  }
  // The joints outside the MPC get no gravity torques.
  fillOtherJointsHold(robotState, /*kpScale=*/1.0, robotJointAction);
  // The posture errors and the gravity torques of the settling robot are in the
  // telemetry (robot/state): the control thread logs none of it.
}

void MrtJointControllerCore::fillGravityCompAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  // The base-held gravity torques g_j(q). This mode is operated with the robot
  // SUSPENDED FROM THE GANTRY, which holds the base externally, so g_j(q) is
  // the correct compensation and the feet carry nothing.
  //
  // Off the gantry it would not be: for a floating base static equilibrium is
  // g(q) = S^T tau + J_c^T f, so a robot standing on its own feet needs tau =
  // g_j(q) - J_{c,j}^T f, and the contact term dominates at a bent knee (about
  // 135 Nm against 7 Nm at the shipped Atlas stance, 23 Nm against 3.4 Nm on
  // the SA01 crouch). With kp = 0 the feedforward is all that holds the robot,
  // so commanding g_j(q) alone on the ground leaves the ground reaction's
  // moment unopposed at the knee and the crouch runs away. Do not run this mode
  // with the robot bearing its own weight without adding that term back -
  // testContactConstraintScheduleGating pins the magnitudes.
  const vector_t& gravityJointTorques = computeGravityCompensation(robotState);
  const JointPdGains& gains = pdGains_.gains();
  for (size_t i = 0; i < mpcJointIndices_.size(); ++i) {
    const size_t index = mpcJointIndices_[i];
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, index);
    action.q_des = robotState.getJointPosition(index);
    action.qd_des = 0.0;
    action.kp = 0.0;
    action.kd = gains.mpcJointKd[i] * gains.gravityCompDampingFraction;
    action.feed_forward_effort =
        clampedMpcJointFeedforward(i, gravityJointTorques[i]);
  }
  // The other joints keep their posture with half their position gain.
  fillOtherJointsHold(robotState, kGravityCompOtherJointKpScale,
                      robotJointAction);
}

void MrtJointControllerCore::fillSafetyAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  const scalar_t time = currentMpcObservation_.time;
  // Capture the clock origin and the posture to hold on the first cycle in the
  // mode. setControlMode() only arms the decay: neither the observation time of
  // the cycle nor a RobotState is in hand there.
  //
  // The posture held is the MEASURED one at entry, not the nominal: SAFETY is
  // entered when something has already gone wrong, and commanding a return to
  // the nominal stance at full gain would be a lunge, not a safe stop.
  if (!safetyDecayStartTime_.has_value()) {
    // Sized by the constructor: no allocation.
    for (size_t i = 0; i < mpcJointIndices_.size(); ++i) {
      safetyHoldMpcJointPositions_[i] =
          robotState.getJointPosition(mpcJointIndices_[i]);
    }
    for (size_t i = 0; i < otherJointIndices_.size(); ++i) {
      safetyHoldOtherJointPositions_[i] =
          robotState.getJointPosition(otherJointIndices_[i]);
    }
    safetyDecayStartTime_ = time;
    safetyDecayLatchedFactor_ = 1.0;
    postEvent(ControllerEventCode::kSafetyEntered, safetyDecayTimeConstant_);
  }

  // Captured above: value_or() only spares the reader a second check. Latched:
  // alpha never rises within this stay in SAFETY
  // (safety_decay::latchedFactor()).
  const scalar_t startTime = safetyDecayStartTime_.value_or(time);
  const scalar_t alpha = safety_decay::latchedFactor(
      safetyDecayLatchedFactor_, time - startTime, safetyDecayTimeConstant_);
  safetyDecayLatchedFactor_ = alpha;
  if (alpha == 0.0 && !safetyDecayComplete_) {
    safetyDecayComplete_ = true;
    postEvent(ControllerEventCode::kSafetyDecayComplete);
  }

  // alpha * (kp * (q_hold - q) - kd * qd), assembled through the gains so that
  // RobotJointAction's own getTotalFeedbackJointTorque() produces it. No
  // feedforward: nothing here depends on the model or the policy.
  const JointPdGains& gains = pdGains_.gains();
  for (size_t i = 0; i < mpcJointIndices_.size(); ++i) {
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, mpcJointIndices_[i]);
    action.q_des = safetyHoldMpcJointPositions_[i];
    action.qd_des = 0.0;
    action.kp = alpha * gains.mpcJointKp[i];
    action.kd = alpha * gains.mpcJointKd[i];
    action.feed_forward_effort = 0.0;
  }
  for (size_t i = 0; i < otherJointIndices_.size(); ++i) {
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, otherJointIndices_[i]);
    action.q_des = safetyHoldOtherJointPositions_[i];
    action.qd_des = 0.0;
    action.kp = alpha * gains.otherJointKp[i];
    action.kd = alpha * gains.otherJointKd[i];
    action.feed_forward_effort = 0.0;
  }
}

void MrtJointControllerCore::fillHoldAction(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  if (holdGravityComp_.load()) {
    fillGravityCompAction(robotState, robotJointAction);
  } else {
    fillJointPdAction(robotState, robotJointAction);
  }
}

void MrtJointControllerCore::fillOtherJointsHold(
    const ::robot::model::RobotState& robotState,
    scalar_t kpScale,
    ::robot::model::RobotJointAction& robotJointAction) {
  const JointPdGains& gains = pdGains_.gains();
  for (size_t i = 0; i < otherJointIndices_.size(); ++i) {
    const size_t index = otherJointIndices_[i];
    ::robot::model::JointAction& action =
        jointActionUnchecked(robotJointAction, index);
    action.q_des = nominalJointPosition(robotState, index);
    action.qd_des = 0.0;
    action.kp = gains.otherJointKp[i] * kpScale;
    action.kd = gains.otherJointKd[i];
    action.feed_forward_effort = 0.0;
  }
}

void MrtJointControllerCore::applyEntryBlend(
    const ::robot::model::RobotState& robotState,
    ::robot::model::RobotJointAction& robotJointAction) {
  const scalar_t startTime = entryBlendStartTime_.load();
  if (startTime < 0.0) return;
  const scalar_t alpha =
      mpcEntryBlendTime_ > 0.0
          ? (currentMpcObservation_.time - startTime) / mpcEntryBlendTime_
          : 1.0;
  if (alpha >= 1.0) {
    entryBlendStartTime_.store(-1.0);
    return;
  }
  // The total torque kp (q_des - q) + kd (qd_des - qd) + ff moves linearly from
  // the held action to the MPC action at every measured q and qd
  // (blendJointActionLinearInTorque(): the gains blend linearly, the targets as
  // gain-weighted means). Blending every field on its own is not linear in the
  // torque (kp q_des is the product of two blended fields), and blending the
  // feedforward alone would leave the PD term to jump. The held action goes
  // into a workspace of the robot's size: a copy of equal sizes, no
  // allocation.
  holdAction_ = robotJointAction;
  fillHoldAction(robotState, holdAction_);
  const scalar_t a = std::max(alpha, 0.0);
  const std::array<const std::vector<size_t>* absl_nonnull, kNumMrtJointGroups>
      jointGroups{&mpcJointIndices_, &otherJointIndices_};
  for (const std::vector<size_t>* absl_nonnull indices : jointGroups) {
    for (size_t index : *indices) {
      blendJointActionLinearInTorque(
          jointActionUnchecked(holdAction_, index), a,
          jointActionUnchecked(robotJointAction, index));
    }
  }
}

std::optional<ContactMask> MrtJointControllerCore::getPlannedContactFlags(
    scalar_t time) const {
  if (!policyActivated_.load()) return std::nullopt;
  return ContactMask::fromModeNumber(
      mpcLink_->getPolicy().modeSchedule_.modeAtTime(time),
      measuredContactFlags_.size());
}

bool MrtJointControllerCore::getPlannedContactSwitchTimes(
    scalar_t time,
    absl::Span<scalar_t> timeSinceSwitch,
    absl::Span<scalar_t> timeToSwitch) const {
  if (!policyActivated_.load()) return false;
  plannedContactSwitchTimes(mpcLink_->getPolicy().modeSchedule_, time,
                            measuredContactFlags_.size(), timeSinceSwitch,
                            timeToSwitch);
  return true;
}

}  // namespace ocs2::legged
