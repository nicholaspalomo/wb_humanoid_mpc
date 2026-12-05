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

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/manifold/StateManifold.h"
#include "ocs2_mpc/CommandData.h"
#include "ocs2_mpc/SystemObservation.h"

#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc/mrt/ContactEstimateIntake.h"
#include "legged_common_mpc/mrt/ControllerEvent.h"
#include "legged_common_mpc/mrt/ControllerEventSink.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/JointPdGainsSource.h"
#include "legged_common_mpc/mrt/LookaheadPolicyEvaluator.h"
#include "legged_common_mpc/mrt/MpcLink.h"
#include "legged_common_mpc/mrt/MpcResetSupervisor.h"
#include "legged_common_mpc/mrt/MrtPolicyFormulation.h"
#include "legged_common_mpc/mrt/SafetyDecay.h"
#include "legged_common_mpc/pinocchio_model/RealtimeRigidBodyDynamics.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

/**
 * What the MRT joint controllers of both formulations share
 * (CentroidalMpcMrtJointController, WBMpcMrtJointController, which each own
 * one): the MPC link, the joint PD gains, the measured contact state, the
 * control modes and their actions (ZERO_TORQUE, JOINT_PD, GRAVITY_COMP,
 * SAFETY), the hold and the ramp into WB_MPC, and the control cycle that
 * evaluates the policy in use. The formulation's part of the cycle is the
 * MrtPolicyFormulation passed to computeJointControlAction().
 *
 * computeJointControlAction() and the mode setters run on the control thread
 * and allocate nothing once the core is built; setPdGains(), pollPdGainsFile(),
 * requestMpcReset(), isMpcHealthy() and the reset supervisor may be called from
 * any thread. The formulation-facing accessors are for the control thread.
 */
class MrtJointControllerCore {
 public:
  /** What a controller builds before its core: everything that can fail. */
  struct Parts {
    /** The class name the events and log lines name; a string literal. */
    const char* absl_nonnull controllerName;
    /** The MPC (MpcLink.h); null when the controller's link factory made
     * none, which checkMpcLink() reports. */
    std::unique_ptr<MpcLink> mpcLink;
    /** The model whose Pinocchio configuration the gravity torques are taken
     * at (MpcRobotModelBase::fillGeneralizedCoordinatesFromMeasurement());
     * cloned. */
    const MpcRobotModelBase<scalar_t>* absl_nonnull measurementModel;
    /** The dimensions of the state and the input of the policies. */
    size_t policyStateDim;
    size_t policyInputDim;
    /** The manifold of the policies' state (stateManifoldOf()), never null. */
    std::shared_ptr<const StateManifold> stateManifold;
    /** The rigid-body dynamics of the control cycle, never null. */
    std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics;
    /** [N] The robot's weight (computeRobotWeight()). */
    scalar_t robotWeight;
    /** The gains file the gains came from (JointPdGainsSource). */
    std::string pdGainsFile;
    JointPdGainsSource::Initial initialPdGains;
  };

  /**
   * A core for the robot `robotDescription` and the joints and contacts of
   * `modelSettings`, whose joints the robot description must have (the
   * controllers' Create() checks them by name first; a missing one ends the
   * process here).
   */
  MrtJointControllerCore(
      const ::robot::model::RobotDescription& robotDescription,
      const ModelSettings& modelSettings,
      Parts parts);

  // The link's reset target holds the controller: neither copied nor moved.
  MrtJointControllerCore(const MrtJointControllerCore&) = delete;
  MrtJointControllerCore& operator=(const MrtJointControllerCore&) = delete;
  /** Does not stop the link: the owner calls stopMpcLink() first. */
  ~MrtJointControllerCore() = default;

  /** InvalidArgument when the controller's link factory made no link. */
  absl::Status checkMpcLink() const;

  /** Stops the link (MpcLink::stop(); for InProcessMpcLink: joins the solver
   * thread). The controllers call it first in their destructors, before
   * anything their reset target reads goes away. */
  void stopMpcLink();

  /** Takes the newest policy into use, then whether one has arrived. */
  bool ready() {
    mpcLink_->updatePolicy();
    return mpcLink_->initialPolicyReceived();
  }
  /** Whether a policy has arrived. */
  bool ready() const { return mpcLink_->initialPolicyReceived(); }

  /** Starts the MPC link (MpcLink::start()) from the observation of
   * `initRobotState`. Call it once, before the control loop. */
  void startMpcThread(const ::robot::model::RobotState& initRobotState,
                      MrtPolicyFormulation& formulation);

  /**
   * One control cycle: passes the measured state to the MPC and writes the
   * action of the control mode into `robotJointAction`, a RobotJointAction of
   * the constructor's robot description whose joints are reached without a
   * check.
   *
   * In WB_MPC the policy is read one lookahead (the time since the previous
   * cycle, clamped to [kMinPolicyLookahead, kMaxPolicyLookahead]) after the
   * measurement, while its feedback acts on the error at the measurement time
   * (LookaheadPolicyEvaluator); `formulation` turns it into the MPC joints'
   * action, and the joints outside the MPC hold the nominal posture. Every
   * feedforward torque is clamped to its joint's max_joint_torque, in every
   * mode. A policy the realtime evaluator refuses is never evaluated by
   * MRT_BASE (which allocates, and aborts on a malformed policy): the robot is
   * held with the JOINT_PD action, and kPolicyRefused posted, until a policy it
   * evaluates is in use. Allocates nothing, takes no lock and writes no log
   * line (reports go to the event sink).
   */
  void computeJointControlAction(
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction,
      MrtPolicyFormulation& formulation);

  /** Passes the controller the gains of a complete gains file
   * (JointPdGainsSource::set()). Thread-safe. */
  absl::Status setPdGains(const mpc_config::JointPdGainsFile& gains) {
    return pdGains_.set(gains);
  }
  /** Reloads the gains file when it was written since it was last read
   * (JointPdGainsSource::pollFile()). Thread-safe. */
  void pollPdGainsFile() { pdGains_.pollFile(); }
  /** The gains the control thread commands. Control thread. */
  const JointPdGains& getPdGains() const { return pdGains_.gains(); }

  /**
   * Sets the control mode. The passive modes (ZERO_TORQUE, JOINT_PD,
   * GRAVITY_COMP, SAFETY) compute their action here, independent of the MPC;
   * WB_MPC (or MPC_ACTIVE) executes the MPC policy.
   *
   * Entering WB_MPC from a passive mode resets the MPC from the observation at
   * that moment (requestMpcResetAndHold()): the controller keeps the action of
   * the mode it came from (JOINT_PD for ZERO_TORQUE and SAFETY) until a policy
   * solved after that reset is active, then ramps into it over
   * mpcEntryBlendTime (0: at once). Entering SAFETY abandons a pending hold.
   * Allocates nothing. Control thread.
   */
  void setControlMode(absl::string_view mode);
  const std::string& getControlMode() const { return controlMode_; }

  /**
   * Requests a reset of the MPC, served before its next solve
   * (MpcLink::requestReset()): the policy in use is executed until the first
   * policy solved after the reset replaces it. Callable from any thread.
   */
  void requestMpcReset() {
    // The policy in use no longer counts as solved after every reset requested
    // (getPlannedContactFlags()).
    policyActivated_.store(false);
    mpcLink_->requestReset();
  }

  /**
   * requestMpcReset(), and WB_MPC holds the robot until a policy solved after
   * the reset is active: with the GRAVITY_COMP action when `holdGravityComp`,
   * with the JOINT_PD action otherwise, then it ramps into the MPC action over
   * mpcEntryBlendTime. Control thread.
   */
  void requestMpcResetAndHold(bool holdGravityComp);

  /** Requests a reset of the solver alone (ResetKind::kSolver), for a policy
   * that diverged: the schedule in execution stays. Control thread. */
  void requestSolverReset() {
    policyActivated_.store(false);
    mpcLink_->requestReset(MpcResetSupervisor::ResetKind::kSolver);
  }

  /** False while the MPC solver keeps failing (MpcResetSupervisor): WB_MPC then
   * holds the robot with the JOINT_PD action. Thread-safe. */
  bool isMpcHealthy() const { return mpcLink_->isHealthy(); }
  const MpcResetSupervisor& getResetSupervisor() const {
    return mpcLink_->getResetSupervisor();
  }

  /** True while WB_MPC is holding the robot for a policy solved after the last
   * reset (or for a healthy solver). */
  bool isHolding() const { return awaitingPostResetPolicy_.load(); }
  /** True while the entry into WB_MPC is being held or blended. */
  bool isEnteringMpc() const {
    return awaitingPostResetPolicy_.load() ||
           entryBlendStartTime_.load() >= 0.0;
  }

  /** Sets the nominal joint positions of JOINT_PD, indexed like the
   * RobotDescription's joints. A joint without an entry (all of them while it
   * is empty) holds its current position. Allocates nothing for up to one
   * entry per joint. */
  void setNominalJointPositions(absl::Span<const scalar_t> jointPositions) {
    // assign() reuses the capacity reserved at construction: no allocation on
    // the control thread.
    nominalJointPositions_.assign(jointPositions.begin(), jointPositions.end());
  }
  /** The nominal position of the robot joint `index`, or its measured one in
   * `robotState` when the nominal posture has no entry for it. */
  scalar_t nominalJointPosition(const ::robot::model::RobotState& robotState,
                                size_t index) const {
    return index < nominalJointPositions_.size()
               ? nominalJointPositions_[index]
               : robotState.getJointPosition(index);
  }

  const SystemObservation& getCurrentObservation() const {
    return currentMpcObservation_;
  }

  /**
   * Contact flags the MPC policy being executed plans for `time`. Empty until a
   * policy solved after every reset requested so far is in use (in WB_MPC; the
   * passive modes leave the last answer). Control thread: the policy is not
   * thread-safe.
   */
  std::optional<ContactMask> getPlannedContactFlags(scalar_t time) const;

  /**
   * Each contact's time [s] since its last and until its next planned switch
   * around `time` in the mode schedule of the policy being executed
   * (plannedContactSwitchTimes(), +infinity where it shows none), written to
   * the first entries of `timeSinceSwitch` and `timeToSwitch`. False, with
   * nothing written, while getPlannedContactFlags() is empty. Allocates
   * nothing; the same thread as getPlannedContactFlags().
   */
  bool getPlannedContactSwitchTimes(scalar_t time,
                                    absl::Span<scalar_t> timeSinceSwitch,
                                    absl::Span<scalar_t> timeToSwitch) const;

  /**
   * Sets the source of the measured contact state
   * (robot_model/ContactEstimator.h), asked once per control cycle: its answer
   * is the observation mode handed to the MPC and gates the planned contact
   * wrenches (ContactWrenchGate). Defaults to the flags of the RobotState
   * (RobotStateContactEstimator). Control thread, between cycles: a non-null
   * estimator is taken without allocating; a null pointer restores the
   * default, which allocates it and is for start-up only.
   */
  void setContactEstimator(
      std::shared_ptr<::robot::model::ContactEstimator> contactEstimator);
  const ::robot::model::ContactEstimator& getContactEstimator() const {
    return *contactEstimator_;
  }
  /** Measured contact flags of the last control cycle: a mask of the model's
   * contact set, all inactive before the first cycle. */
  const ContactMask& getMeasuredContactFlags() const {
    return measuredContactFlags_;
  }
  /** The control cycles whose contact estimate was refused for not including
   * one flag per contact point (ContactEstimateIntake). Thread-safe. */
  uint64_t getNumRefusedContactEstimates() const {
    return contactEstimateIntake_.numRefused();
  }

  /**
   * Sets the shaping of the planned contact wrenches at touch-down
   * (ContactWrenchGate). A configuration ContactWrenchGate::validateConfig()
   * refuses keeps the gate in use and posts kContactWrenchGateRefused.
   */
  void setContactWrenchGateConfig(const ContactWrenchGate::Config& config);
  const ContactWrenchGate& getContactWrenchGate() const {
    return contactWrenchGate_;
  }

  /**
   * Sets where the control thread's reports go (ControllerEventSink.h).
   * nullptr: LoggingControllerEventSink, which logs at once. Set it before the
   * control loop runs; the sink must outlive the core.
   */
  void setEventSink(ControllerEventSink* absl_nullable eventSink);
  /** Passes an event to the event sink. Control thread. */
  void postEvent(ControllerEventCode code,
                 scalar_t value0 = 0.0,
                 scalar_t value1 = 0.0,
                 absl::string_view text = {});

  /** The joint names of the robot description, by joint index. */
  const std::vector<std::string>& getRobotJointNames() const {
    return robotJointNames_;
  }

  /** The input of the policy last executed (or what the formulation reported
   * in its place, setLatestPolicyInput()). */
  const vector_t& getLatestPolicyInput() const { return latestPolicyInput_; }
  /** Replaces the latest policy input with `input`, sized like it: a copy
   * without allocation. Control thread. */
  void setLatestPolicyInput(const vector_t& input) {
    latestPolicyInput_ = input;
  }
  const CommandData& getCommandData() const { return mpcLink_->getCommand(); }

  /**
   * Sets the duration [s] of the ramp into WB_MPC after a hold (0, the
   * default: switch at once): the commanded torque of every joint moves
   * linearly from the held action's to the MPC action's, at every measured
   * state (blendJointActionLinearInTorque()). Negative values are taken as 0.
   */
  void setMpcEntryBlendTime(scalar_t seconds) {
    mpcEntryBlendTime_ = std::max(0.0, seconds);
  }
  scalar_t getMpcEntryBlendTime() const { return mpcEntryBlendTime_; }

  /**
   * Sets the time constant [s] of the SAFETY decay, no shorter than
   * safety_decay::kMinTimeConstant. In SAFETY the robot holds the posture it
   * had at mode entry with a joint PD whose gains are both multiplied by the
   * latched alpha(t) = exp(-t / tau) (safety_decay::latchedFactor()), down to
   * zero torque below safety_decay::kCutoff.
   */
  void setSafetyDecayTimeConstant(scalar_t seconds) {
    safetyDecayTimeConstant_ =
        std::max(safety_decay::kMinTimeConstant, seconds);
  }
  scalar_t getSafetyDecayTimeConstant() const {
    return safetyDecayTimeConstant_;
  }

  // For the formulation, on the control thread.

  /** The robot joint indices of the MPC joints, in the model's joint order. */
  const std::vector<size_t>& mpcJointIndices() const {
    return mpcJointIndices_;
  }
  /** Whether the policy evaluated this cycle was solved after every reset
   * requested before the cycle. */
  bool isPostResetPolicyActive() const { return postResetPolicyActive_; }
  /** The rigid-body dynamics of the control cycle; workspaces, not
   * thread-safe. */
  RealtimeRigidBodyDynamics& rigidBodyDynamics() { return *rigidBodyDynamics_; }
  /** [N] The weight the feet measured in contact share in WB_MPC before a
   * policy. */
  scalar_t robotWeight() const { return robotWeight_; }
  /** Applies the contact wrench gate of the measured contact state to
   * `wrenchContactsEwrtWorld`, one world-frame wrench per contact. */
  void gateContactWrenches(
      ContactArray<vector6_t>& wrenchContactsEwrtWorld) const {
    contactWrenchGate_.apply(wrenchContactsEwrtWorld);
  }

  /**
   * The base-held gravity torques g_j(q) of the MPC joints at the measured
   * configuration, via Pinocchio's nonLinearEffects at zero velocity: what
   * each joint must apply to hold the chain distal to it, with the base
   * externally supported and the feet carrying nothing. Correct for a robot
   * hanging on the gantry, which is how GRAVITY_COMP is operated; NOT what a
   * robot standing on its own feet needs, whose joint rows also include
   * -J_{c,j}^T f. The result is a workspace, valid until the next call.
   */
  const vector_t& computeGravityCompensation(
      const ::robot::model::RobotState& robotState);

  /** `jointTorque` clamped to the torque limit of MPC joint `mpcJoint` (|ff| <=
   * max_joint_torque). */
  scalar_t clampedMpcJointFeedforward(size_t mpcJoint,
                                      scalar_t jointTorque) const;

 private:
  /** Writes the observation of `robotState` into currentMpcObservation_: the
   * formulation's state and input, the time and the measured contact mode. */
  void updateMpcObservation(const ::robot::model::RobotState& robotState,
                            MrtPolicyFormulation& formulation);

  /** WB_MPC once the hold is over: the formulation's action of the policy in
   * use, or of the weight compensation before the first one. False, with the
   * hold armed and its action written, for a policy the evaluator refuses. */
  bool fillMpcAction(const ::robot::model::RobotState& robotState,
                     bool handedOverThisCycle,
                     ::robot::model::RobotJointAction& robotJointAction,
                     MrtPolicyFormulation& formulation);

  /** Keeps the elapsed times of the time-keyed actions across a rewind of
   * `rewind` seconds, and holds. */
  void handleClockRewind(scalar_t rewind, MrtPolicyFormulation& formulation);

  /** Arms the hold of requestMpcResetAndHold() without requesting a reset. */
  void armHold(bool holdGravityComp);

  /**
   * Posts kPolicyUpdateLockContended once per run of failed try-locks of the
   * MRT's policy buffer longer than
   * MRT_BASE::kPolicyUpdateLockContentionThreshold.
   */
  void reportPolicyUpdateLockContention();

  /** The action of the passive mode controlMode_. */
  void fillPassiveAction(const ::robot::model::RobotState& robotState,
                         ::robot::model::RobotJointAction& robotJointAction);
  /** ZERO_TORQUE: no gain and no feedforward on any joint. */
  void fillZeroJointTorqueAction(
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction);
  /** JOINT_PD: PD to the nominal posture, with the gravity torques as the MPC
   * joints' feedforward. */
  void fillJointPdAction(const ::robot::model::RobotState& robotState,
                         ::robot::model::RobotJointAction& robotJointAction);
  /** GRAVITY_COMP: the gravity torques with light damping on the MPC joints,
   * which move compliantly (the robot hangs on the gantry). */
  void fillGravityCompAction(
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction);
  /** SAFETY: PD about the posture at entry, both gains decaying to zero. */
  void fillSafetyAction(const ::robot::model::RobotState& robotState,
                        ::robot::model::RobotJointAction& robotJointAction);
  /** The action held while entering WB_MPC: that of the mode the controller
   * came from. */
  void fillHoldAction(const ::robot::model::RobotState& robotState,
                      ::robot::model::RobotJointAction& robotJointAction);
  /** The joints outside the MPC in JOINT_PD, GRAVITY_COMP (kpScale 0.5), the
   * hold and WB_MPC: their nominal posture, so that no hand-over between those
   * modes moves them. */
  void fillOtherJointsHold(const ::robot::model::RobotState& robotState,
                           scalar_t kpScale,
                           ::robot::model::RobotJointAction& robotJointAction);
  /** Blends the MPC action in `robotJointAction` with the held action
   * according to the entry ramp, if one is running. */
  void applyEntryBlend(const ::robot::model::RobotState& robotState,
                       ::robot::model::RobotJointAction& robotJointAction);

  const char* absl_nonnull controllerName_;
  // The MPC: observations out, policies in, resets and health. First, so that
  // it is destroyed last.
  std::unique_ptr<MpcLink> mpcLink_;
  JointPdGainsSource pdGains_;

  std::shared_ptr<::robot::model::ContactEstimator> contactEstimator_;
  // Of the last control cycle, from contactEstimator_; sized to the contact
  // set at construction.
  ContactMask measuredContactFlags_;
  // Takes or refuses each estimate into measuredContactFlags_.
  ContactEstimateIntake contactEstimateIntake_;
  // Advanced with measuredContactFlags_ every cycle.
  ContactWrenchGate contactWrenchGate_;
  std::vector<bool> estimatedContactFlags_;  ///< the contact estimator's answer
  // The policy in use was solved after every reset requested so far
  // (MRT_BASE::isActivePolicyCurrent() and no reset outstanding). Written by
  // the control thread, read by getPlannedContactFlags().
  std::atomic<bool> policyActivated_{false};
  /// The same, as the control thread found it at the start of this WB_MPC
  /// cycle (isPostResetPolicyActive()).
  bool postResetPolicyActive_ = false;

  // Where the control thread reports (setEventSink()); never null.
  ControllerEventSink* absl_nonnull eventSink_;
  /// The weight-compensating action of WB_MPC without a policy was reported
  /// since the last mode change.
  bool noPolicyReported_ = false;
  /// A refused policy (kPolicyRefused) was reported since the last cycle that
  /// evaluated one.
  bool refusedPolicyReported_ = false;

  // The model of computeGravityCompensation(), never null.
  std::unique_ptr<MpcRobotModelBase<scalar_t>> measurementModel_;
  const std::vector<size_t> mpcJointIndices_;
  const std::vector<size_t> otherJointIndices_;
  /// The joints of the robot description, by joint index.
  const std::vector<std::string> robotJointNames_;

  SystemObservation currentMpcObservation_;
  scalar_t previousObservationTime_ = 0.0;  ///< [s] for the policy lookahead
  vector_t latestPolicyInput_;

  // The manifold of the policies' state, never null; declared before
  // policyEvaluator_, which retains a pointer to it. A std::shared_ptr because
  // the MRT and the rollout of OCS2 take the manifold as one.
  const std::shared_ptr<const StateManifold> stateManifold_;
  // The policy in use, evaluated without MRT_BASE::evaluatePolicy()'s heap
  // allocations and logging for a command one lookahead after the
  // measurement, into outputs sized once for the model.
  LookaheadPolicyEvaluator policyEvaluator_;
  vector_t mpcPolicyState_;
  vector_t mpcPolicyInput_;
  // The gravity torques and the inverse dynamics of the cycle, without a heap
  // allocation. Never null.
  std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics_;
  const scalar_t robotWeight_;      ///< [N]
  vector_t gravityJointPositions_;  ///< computeGravityCompensation()'s joint
                                    ///< positions
  vector_t gravityCoordinates_;     ///< and Pinocchio configuration q (nq)

  std::string controlMode_ = "WB_MPC";  ///< see setControlMode()
  /// Nominal positions of JOINT_PD, by robot joint index; capacity for one per
  /// joint reserved at construction.
  std::vector<scalar_t> nominalJointPositions_;

  // The hold and the ramp into WB_MPC. Armed by the mode switch, read in the
  // control loop.
  scalar_t mpcEntryBlendTime_ = 0.0;  ///< [s] 0: immediate switch (default)
  /// Holding the previous mode's action until a post-reset policy is active.
  std::atomic<bool> awaitingPostResetPolicy_{false};
  /// The held action is GRAVITY_COMP (else JOINT_PD).
  std::atomic<bool> holdGravityComp_{false};
  /// Observation time the ramp started at; < 0: no ramp running.
  std::atomic<scalar_t> entryBlendStartTime_{-1.0};
  /// The held action the ramp blends from (applyEntryBlend()), a workspace of
  /// the robot's size.
  ::robot::model::RobotJointAction holdAction_;

  // SAFETY, captured on the first cycle in the mode.
  scalar_t safetyDecayTimeConstant_ = safety_decay::kDefaultTimeConstant;
  /// Observation time at entry; nullopt until the first cycle in the mode
  /// captures it. Negative once a clock rewind past the entry has shifted it
  /// (handleClockRewind()).
  std::optional<scalar_t> safetyDecayStartTime_;
  /// The alpha of the last SAFETY cycle, which the next may not exceed
  /// (safety_decay::latchedFactor()); 1 at entry.
  scalar_t safetyDecayLatchedFactor_ = 1.0;
  /// alpha has reached zero in this stay in SAFETY (kSafetyDecayComplete
  /// posted).
  bool safetyDecayComplete_ = false;
  vector_t safetyHoldMpcJointPositions_;    ///< captured at entry
  vector_t safetyHoldOtherJointPositions_;  ///< captured at entry
};

}  // namespace ocs2::legged
