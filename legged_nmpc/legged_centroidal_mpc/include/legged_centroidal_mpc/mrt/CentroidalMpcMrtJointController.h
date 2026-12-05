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

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/manifold/StateManifold.h"
#include "ocs2_core/reference/TargetTrajectories.h"
#include "ocs2_mpc/CommandData.h"
#include "ocs2_mpc/MPC_BASE.h"
#include "ocs2_mpc/MPC_MRT_Interface.h"
#include "ocs2_mpc/SystemObservation.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"

#include "legged_centroidal_mpc/common/CentroidalMpcRobotModel.h"
#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc/mrt/ControllerEventSink.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/JointPdGainsSource.h"
#include "legged_common_mpc/mrt/MpcLink.h"
#include "legged_common_mpc/mrt/MpcResetSupervisor.h"
#include "legged_common_mpc/mrt/MrtJointControllerCore.h"
#include "legged_common_mpc/mrt/MrtPolicyFormulation.h"
#include "legged_common_mpc/pinocchio_model/RealtimeRigidBodyDynamics.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/ControllerBase.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

/**
 * The joint controller of a robot run by the centroidal MPC: every control
 * cycle it passes the measured state to the MPC (through its MpcLink),
 * evaluates the policy in use and commands each joint a PD target with an
 * inverse-dynamics feedforward, or the action of a passive mode (ZERO_TORQUE,
 * JOINT_PD, GRAVITY_COMP, SAFETY). Build it with Create().
 *
 * What it shares with WBMpcMrtJointController (the link, the PD gains, the
 * measured contact state, the modes and the control cycle) is its
 * MrtJointControllerCore, whose documentation the forwarding methods below
 * refer to; the controller is the core's MrtPolicyFormulation: the centroidal
 * observation, the execution of a centroidal policy and the weight
 * compensation before the first one.
 *
 * computeJointControlAction() and the mode setters run on the control thread;
 * setPdGains(), pollPdGainsFile() and requestMpcReset() may be called from any
 * other thread, as each says.
 */
class CentroidalMpcMrtJointController final
    : public ::robot::model::ControlBase,
      public MrtPolicyFormulation {
 public:
  /**
   * A controller whose MPC runs in this process (InProcessMpcLink over `mpc`).
   *
   * @param [in] mpc: The underlying MPC class to be used; it must outlive the
   * controller.
   * @param [in] solverObservationObserver: Called with the observation of every
   * solve, on the solver thread right before it
   * (InProcessMpcLink::Config::solverObservationObserver), and kept by the
   * link: the observe() of the MPC's ProceduralMpcMotionManager, whose measured
   * motion needs the observation's joint velocities, as the MPC node wires it;
   * null for an MPC without one.
   * @param [in] mpcDesiredFrequency: The max frequency to run the mpc at; <= 0
   * runs the solves back to back.
   * @param [in] pdGainsFile: the robot's joint_pd_gains.textproto
   * (loadJointPdGains()), required: the controller has no gains of its own.
   * Reloaded by pollPdGainsFile().
   * @return The errors of loadRequiredJointPdGains(), including the file path:
   * InvalidArgument when `pdGainsFile` is empty, cannot be read or is refused
   * (a default_gains without kp, kd and max_joint_torque included), NotFound
   * when it does not exist (the controller does not start on gains nobody wrote
   * for the robot). NotFound identifying the joint when `modelSettings` lists a
   * joint (an MPC joint or a fixed one) that `robotDescription` does not have.
   */
  static absl::StatusOr<std::unique_ptr<CentroidalMpcMrtJointController>>
  Create(const ::robot::model::RobotDescription& robotDescription,
         const ModelSettings& modelSettings,
         const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
         MPC_BASE& mpc,
         MPC_MRT_Interface::SolverObservationObserver solverObservationObserver,
         PinocchioInterface pinocchioInterface,
         scalar_t mpcDesiredFrequency,
         absl::string_view pdGainsFile,
         const MpcRobotModelBase<scalar_t>* absl_nullable
         effectiveMpcRobotModel = nullptr);

  /**
   * A controller that reaches its MPC through the link `mpcLinkFactory` makes
   * (MpcLink.h), for instance a remote one. The factory is called once, here,
   * with this controller's reset target.
   *
   * @return The errors of the other Create(), and InvalidArgument when the
   * factory makes no link.
   */
  static absl::StatusOr<std::unique_ptr<CentroidalMpcMrtJointController>>
  Create(const ::robot::model::RobotDescription& robotDescription,
         const ModelSettings& modelSettings,
         const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
         const MpcLinkFactory& mpcLinkFactory,
         PinocchioInterface pinocchioInterface,
         absl::string_view pdGainsFile,
         const MpcRobotModelBase<scalar_t>* absl_nullable
         effectiveMpcRobotModel = nullptr);

  /**
   * Destructor. Stops the link (for InProcessMpcLink: the solver thread) and
   * waits for it.
   */
  ~CentroidalMpcMrtJointController() override;

  // The link's reset target and the solver thread hold `this`: neither copied
  // nor moved.
  CentroidalMpcMrtJointController(const CentroidalMpcMrtJointController&) =
      delete;
  CentroidalMpcMrtJointController& operator=(
      const CentroidalMpcMrtJointController&) = delete;

  /** Takes the newest policy into use, then whether one has arrived. */
  bool ready() { return core_.ready(); }
  bool ready() const override { return core_.ready(); }

  /**
   * One control cycle (MrtJointControllerCore::computeJointControlAction()).
   * In WB_MPC the planned joint angles and velocities are the PD targets and
   * the feedforward is the floating-base inverse dynamics at the measured
   * state with the planned contact wrenches, gated by the measured contact
   * state; a policy that diverged from the measured joints by more than
   * max_policy_joint_error requests a solver reset (one per post-reset policy,
   * at most one per kDivergenceResetInterval) and has its targets clamped
   * around the measurement. `robotJointAction` is one of the controller's
   * RobotDescription: its joints are reached without a check, which the
   * constructor made once. `time` is unused: the observation time is the
   * RobotState's.
   */
  void computeJointControlAction(
      scalar_t time,
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction) override;

  /** Starts the MPC link (MpcLink::start()) from the observation of
   * `initRobotState`. Call it once, before the control loop. */
  void startMpcThread(const ::robot::model::RobotState& initRobotState) {
    core_.startMpcThread(initRobotState, *this);
  }

  /** MrtJointControllerCore::setPdGains(). Thread-safe. */
  absl::Status setPdGains(const mpc_config::JointPdGainsFile& gains) {
    return core_.setPdGains(gains);
  }
  /** MrtJointControllerCore::pollPdGainsFile(). Thread-safe. */
  void pollPdGainsFile() { core_.pollPdGainsFile(); }
  /** The gains the control thread commands. Control thread. */
  const JointPdGains& getPdGains() const { return core_.getPdGains(); }

  /** MrtJointControllerCore::setControlMode(). Control thread. */
  void setControlMode(absl::string_view mode) { core_.setControlMode(mode); }
  const std::string& getControlMode() const { return core_.getControlMode(); }

  /** MrtJointControllerCore::requestMpcReset(). Callable from any thread. */
  void requestMpcReset() { core_.requestMpcReset(); }
  /** MrtJointControllerCore::requestMpcResetAndHold(): for discontinuities of
   * the plant (a fall caught on the gantry, a reset of the simulator) and for
   * entering WB_MPC. Control thread. */
  void requestMpcResetAndHold(bool holdGravityComp = false) {
    core_.requestMpcResetAndHold(holdGravityComp);
  }

  /** MrtJointControllerCore::isMpcHealthy(). */
  bool isMpcHealthy() const { return core_.isMpcHealthy(); }
  const MpcResetSupervisor& getResetSupervisor() const {
    return core_.getResetSupervisor();
  }

  /** MrtJointControllerCore::setNominalJointPositions(). */
  void setNominalJointPositions(absl::Span<const scalar_t> jointPositions) {
    core_.setNominalJointPositions(jointPositions);
  }

  const SystemObservation& getCurrentObservation() const {
    return core_.getCurrentObservation();
  }

  /** MrtJointControllerCore::getPlannedContactFlags(). Control thread. */
  std::optional<ContactMask> getPlannedContactFlags(scalar_t time) const {
    return core_.getPlannedContactFlags(time);
  }
  /** MrtJointControllerCore::getPlannedContactSwitchTimes(). Control thread.
   */
  bool getPlannedContactSwitchTimes(scalar_t time,
                                    absl::Span<scalar_t> timeSinceSwitch,
                                    absl::Span<scalar_t> timeToSwitch) const {
    return core_.getPlannedContactSwitchTimes(time, timeSinceSwitch,
                                              timeToSwitch);
  }

  /** MrtJointControllerCore::setContactEstimator(); in simulation the nodes
   * install a CheaterSimContactEstimator, and the robot process swaps it live
   * (RobotProcess::applyControllerSettings()). Control thread. */
  void setContactEstimator(
      std::shared_ptr<::robot::model::ContactEstimator> contactEstimator) {
    core_.setContactEstimator(std::move(contactEstimator));
  }
  const ::robot::model::ContactEstimator& getContactEstimator() const {
    return core_.getContactEstimator();
  }
  const ContactMask& getMeasuredContactFlags() const {
    return core_.getMeasuredContactFlags();
  }
  /** MrtJointControllerCore::getNumRefusedContactEstimates(). Thread-safe. */
  uint64_t getNumRefusedContactEstimates() const {
    return core_.getNumRefusedContactEstimates();
  }

  /** MrtJointControllerCore::setContactWrenchGateConfig() (task file
   * `contact_wrench_gate`, hot-reloadable). */
  void setContactWrenchGateConfig(const ContactWrenchGate::Config& config) {
    core_.setContactWrenchGateConfig(config);
  }
  const ContactWrenchGate& getContactWrenchGate() const {
    return core_.getContactWrenchGate();
  }

  /** MrtJointControllerCore::setEventSink(): the robot process hands its
   * RealtimeEventLog. The sink must outlive the controller. */
  void setEventSink(ControllerEventSink* absl_nullable eventSink) {
    core_.setEventSink(eventSink);
  }

  const std::vector<std::string>& getRobotJointNames() const {
    return core_.getRobotJointNames();
  }
  const vector_t& getLatestPolicyInput() const {
    return core_.getLatestPolicyInput();
  }
  const CommandData& getCommandData() const { return core_.getCommandData(); }

  /**
   * @brief Enable/disable using gravity compensation instead of full inverse
   * dynamics feedforward torques in WB_MPC mode.
   */
  void setUseGravityCompFeedforward(bool enable) {
    useGravityCompFeedforward_ = enable;
  }

  /** MrtJointControllerCore::setMpcEntryBlendTime() (the task file's
   * `mpc_entry_blend_time`). */
  void setMpcEntryBlendTime(scalar_t seconds) {
    core_.setMpcEntryBlendTime(seconds);
  }
  scalar_t getMpcEntryBlendTime() const { return core_.getMpcEntryBlendTime(); }
  /** True while the entry into WB_MPC is being held or blended (for tests and
   * diagnostics). */
  bool isEnteringMpc() const { return core_.isEnteringMpc(); }

  /** MrtJointControllerCore::setSafetyDecayTimeConstant() (the task file's
   * `safety_decay_time_constant`). */
  void setSafetyDecayTimeConstant(scalar_t seconds) {
    core_.setSafetyDecayTimeConstant(seconds);
  }
  scalar_t getSafetyDecayTimeConstant() const {
    return core_.getSafetyDecayTimeConstant();
  }

 private:
  /** The controller of Create(), on the gains it loaded; Create() then checks
   * the link the factory made (MrtJointControllerCore::checkMpcLink()). */
  CentroidalMpcMrtJointController(
      const ::robot::model::RobotDescription& robotDescription,
      const ModelSettings& modelSettings,
      const CentroidalMpcRobotModel<scalar_t>& mpcRobotModel,
      const MpcLinkFactory& mpcLinkFactory,
      PinocchioInterface pinocchioInterface,
      std::string pdGainsFile,
      const MpcRobotModelBase<scalar_t>& effectiveMpcRobotModel,
      JointPdGainsSource::Initial initialPdGains,
      std::shared_ptr<const StateManifold> stateManifold,
      std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics);

  // MrtPolicyFormulation, called by core_ on the control thread.

  /** The centroidal state of the measurement, with the measured joint
   * velocities in the input's joint-velocity block. */
  void writeMpcObservation(const ::robot::model::RobotState& robotState,
                           SystemObservation& observation) override;
  /**
   * The planned joint angles and velocities as the MPC joints' PD targets
   * (clamped around the measurement for a diverged policy), and the
   * floating-base inverse dynamics at the measured state, with zero joint
   * accelerations and the gated planned contact wrenches, as their
   * feedforward (or the gravity torques with setUseGravityCompFeedforward()).
   */
  void fillPolicyAction(
      const vector_t& mpcPolicyState,
      const vector_t& mpcPolicyInput,
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction) override;
  /** The MPC joints held at the nominal posture with the base-held inverse
   * dynamics of the robot's weight shared by the feet measured in contact. */
  void fillWeightCompensationAction(
      const ::robot::model::RobotState& robotState,
      vector_t& mpcPolicyState,
      vector_t& mpcPolicyInput,
      ::robot::model::RobotJointAction& robotJointAction) override;
  /** Lets the divergence check request a reset at once again. */
  void onClockRewind() override { lastDivergenceResetTime_ = -1.0; }

  /**
   * Moves the force of each rolling contact in wrenchContactsEwrtWorld_ from
   * the wheel's lowest point to the wheel-center frame the inverse dynamics
   * projects it at: sets the contact's moment to (-r n) x f
   * (torqueWheelEwrtWorld()). Leaves every other contact's wrench untouched.
   * Allocation-free; called on the control thread.
   */
  void applyRollingContactLeverArms();

  /**
   * Method to convert the latest observation msg to a stable desired trajectory
   * (current position, zero velocity and acceleration). The reset target of the
   * MPC link, called on the thread that serves resets.
   *
   * @param [in] currentObservation: The observation to reset to.
   */
  TargetTrajectories currentObservationToResetTrajectory(
      const SystemObservation& currentObservation);

  /** Writes the centroidal state of the measurement into `mpcState`, and its
   * Pinocchio q and v into qPinocchio_ and vPinocchio_. */
  void updateMpcState(vector_t& mpcState,
                      const ::robot::model::RobotState& robotState);
  /**
   * Writes the generalized coordinates of the centroidal `state`
   * (getGeneralizedCoordinates(): its quaternion safely normalized) into
   * plannedCoordinates_, without allocating. Control thread.
   */
  void fillPlannedCoordinates(const vector_t& state);

  // The shared part of the controller: the MPC link, the PD gains, the
  // measured contact state, the modes and the control cycle. First, so that
  // its link is destroyed last; the destructor stops the link before anything
  // its reset target reads goes away.
  MrtJointControllerCore core_;

  // [s] Observation time of the last reset the divergence check requested;
  // < 0: none. Control thread.
  scalar_t lastDivergenceResetTime_ = -1.0;
  // LINT.IfChange(divergence_reset_interval)
  /// [s] The divergence check requests at most one reset per post-reset policy,
  /// and at most one per this interval.
  static constexpr scalar_t kDivergenceResetInterval = 0.5;
  // LINT.ThenChange(//legged_nmpc/docs/mpc_reset/README.md:controller_reset_events)

  PinocchioInterface pinocchioInterface_;
  std::unique_ptr<CentroidalMpcRobotModel<scalar_t>> mpcRobotModelPtr_;
  /// Owned clone of the model matching the OCP input layout (basis-vector
  /// decorator or wrench model). Every input read or write goes through it;
  /// contact wrenches must be read with the state-aware
  /// get...ContactEwrtWorld(state, input, i) accessors because the input-only
  /// get...ContactEwrtParam accessors return the contact-frame wrench in
  /// basis-vector mode.
  std::unique_ptr<MpcRobotModelBase<scalar_t>> effectiveModelPtr_;

  // Workspaces of the control thread, sized by the constructor, so that a cycle
  // allocates nothing in them.
  vector_t qPinocchio_;  ///< generalized coordinates of the measured state
                         ///< (updateMpcState())
  vector_t vPinocchio_;  ///< generalized velocities of the measured state
  vector_t mpcJointPositions_;   ///< the MPC joints' measured positions
  vector_t mpcJointVelocities_;  ///< the MPC joints' measured velocities
  vector_t plannedCoordinates_;  ///< the generalized coordinates of a planned
                                 ///< state (the wrenches' frames)
  vector_t
      policyJointPositions_;  ///< the planned joint angles of the policy in use
  vector_t policyJointVelocities_;  ///< and joint velocities
  vector_t
      zeroJointAccelerations_;  ///< the feedforward's joint accelerations: zero
  /// The world-frame wrench of every contact the feedforward applies (the gated
  /// policy wrenches, or the weight compensation), one per contact, sized at
  /// construction.
  ContactArray<vector6_t> wrenchContactsEwrtWorld_;
  /// [m] The wheel radius of each rolling contact, in contact order; 0 for a
  /// fixed point or a surface contact, whose wrench the controller keeps as
  /// planned. Set at construction.
  ContactArray<scalar_t> rollingWheelRadii_;

  bool useGravityCompFeedforward_ =
      false;  ///< When true, use gravity comp instead of full ID torques in
              ///< WB_MPC mode
};

}  // namespace ocs2::legged
