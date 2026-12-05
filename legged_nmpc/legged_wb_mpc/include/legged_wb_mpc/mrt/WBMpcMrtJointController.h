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

#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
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
#include "legged_wb_mpc/common/WBAccelMpcRobotModel.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/ControllerBase.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

/**
 * The MRT joint controller of the whole-body MPC: every control cycle it hands
 * the MPC the measured state, executes the policy in use as joint position,
 * velocity and feedforward-torque targets (the inverse dynamics of the planned
 * accelerations and contact wrenches), and runs the passive modes (ZERO_TORQUE,
 * JOINT_PD, GRAVITY_COMP, SAFETY) without it. Made by Create().
 *
 * What it shares with CentroidalMpcMrtJointController (the link, the PD gains,
 * the measured contact state, the modes and the control cycle) is its
 * MrtJointControllerCore, whose documentation the forwarding methods below
 * refer to; the controller is the core's MrtPolicyFormulation: the whole-body
 * observation, the execution of a whole-body policy and the weight
 * compensation before the first one.
 *
 * computeJointControlAction() and the mode setters run on the control thread;
 * the PD-gain setters and the reset requests are thread-safe, as documented on
 * each.
 */
class WBMpcMrtJointController final : public ::robot::model::ControlBase,
                                      public MrtPolicyFormulation {
 public:
  /**
   * Makes a controller whose MPC runs in this process (InProcessMpcLink over
   * `mpc`).
   *
   * @param [in] mpc: The underlying MPC class to be used; it must outlive the
   * controller.
   * @param [in] solverObservationObserver: Called with the observation of every
   * solve, on the solver thread right before it
   * (InProcessMpcLink::Config::solverObservationObserver), and kept by the
   * link: the observe() of the MPC's ProceduralMpcMotionManager, as the MPC
   * node wires it; null for an MPC without one.
   * @param [in] mpcDesiredFrequency: The max frequency to run the mpc at; <= 0
   * runs the solves back to back.
   * @param [in] pdGainsFile: the robot's joint_pd_gains.textproto
   * (loadJointPdGains()), required: the controller has no gains of its own.
   * Reloaded by pollPdGainsFile(). Its max_joint_torque bounds every
   * feedforward torque the controller commands, as in the centroidal
   * controller.
   * @return The errors of loadRequiredJointPdGains(), identifying the file:
   * InvalidArgument when `pdGainsFile` is empty, cannot be read or is refused
   * (a default_gains without kp, kd and max_joint_torque included), NotFound
   * when it does not exist - at start-up there are no gains in use to keep.
   * NotFound identifying the joint when `modelSettings` specifies a joint (an
   * MPC joint or a fixed one) that `robotDescription` does not have, and the
   * error of checkContactFramesExist() for contact frames the Pinocchio model
   * does not have.
   */
  static absl::StatusOr<std::unique_ptr<WBMpcMrtJointController>> Create(
      const ::robot::model::RobotDescription& robotDescription,
      const ModelSettings& modelSettings,
      MPC_BASE& mpc,
      MPC_MRT_Interface::SolverObservationObserver solverObservationObserver,
      PinocchioInterface pinocchioInterface,
      scalar_t mpcDesiredFrequency,
      absl::string_view pdGainsFile);

  /**
   * Makes a controller that reaches its MPC through the link `mpcLinkFactory`
   * makes (MpcLink.h), for instance a remote one. The factory is called once,
   * here, with this controller's reset target.
   *
   * @return InvalidArgument when the factory makes no link, and the errors of
   * the overload above.
   */
  static absl::StatusOr<std::unique_ptr<WBMpcMrtJointController>> Create(
      const ::robot::model::RobotDescription& robotDescription,
      const ModelSettings& modelSettings,
      const MpcLinkFactory& mpcLinkFactory,
      PinocchioInterface pinocchioInterface,
      absl::string_view pdGainsFile);

  WBMpcMrtJointController(const WBMpcMrtJointController&) = delete;
  WBMpcMrtJointController& operator=(const WBMpcMrtJointController&) = delete;

  /**
   * Destructor. Stops the link (for InProcessMpcLink: the solver thread) and
   * waits for it.
   */
  ~WBMpcMrtJointController() override;

  bool ready() const override { return core_.ready(); }

  /**
   * One control cycle (MrtJointControllerCore::computeJointControlAction()).
   * In WB_MPC the planned joint angles and velocities are the PD targets and
   * the feedforward is the free-base inverse dynamics of the planned state,
   * joint accelerations and gated contact wrenches. `robotJointAction` is a
   * RobotJointAction of the constructor's robot description: its joints are
   * reached without a check. `time` is unused: the observation time is the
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

  const SystemObservation& getCurrentObservation() const {
    return core_.getCurrentObservation();
  }

  /** MrtJointControllerCore::setControlMode(). The default mode is WB_MPC,
   * which is what the controller did before it had modes. Control thread. */
  void setControlMode(absl::string_view mode) { core_.setControlMode(mode); }
  const std::string& getControlMode() const { return core_.getControlMode(); }

  /** MrtJointControllerCore::setNominalJointPositions(). */
  void setNominalJointPositions(absl::Span<const scalar_t> jointPositions) {
    core_.setNominalJointPositions(jointPositions);
  }

  /** MrtJointControllerCore::setSafetyDecayTimeConstant(). */
  void setSafetyDecayTimeConstant(scalar_t seconds) {
    core_.setSafetyDecayTimeConstant(seconds);
  }
  scalar_t getSafetyDecayTimeConstant() const {
    return core_.getSafetyDecayTimeConstant();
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

  /** MrtJointControllerCore::setContactEstimator(). Control thread. */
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
   * `contact_wrench_gate`). */
  void setContactWrenchGateConfig(const ContactWrenchGate::Config& config) {
    core_.setContactWrenchGateConfig(config);
  }
  const ContactWrenchGate& getContactWrenchGate() const {
    return core_.getContactWrenchGate();
  }

  /** MrtJointControllerCore::setEventSink(). The sink must outlive the
   * controller. */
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

  /** MrtJointControllerCore::requestMpcReset(). Callable from any thread. */
  void requestMpcReset() { core_.requestMpcReset(); }
  /** MrtJointControllerCore::requestMpcResetAndHold(): for discontinuities of
   * the plant and for entering WB_MPC. Control thread. */
  void requestMpcResetAndHold(bool holdGravityComp = false) {
    core_.requestMpcResetAndHold(holdGravityComp);
  }

  /** True while WB_MPC is holding the robot for a policy solved after the last
   * reset (or for a healthy solver). */
  bool isHolding() const { return core_.isHolding(); }

  /** MrtJointControllerCore::isMpcHealthy(). */
  bool isMpcHealthy() const { return core_.isMpcHealthy(); }
  const MpcResetSupervisor& getResetSupervisor() const {
    return core_.getResetSupervisor();
  }

 private:
  /**
   * The controller of Create() once its gains are loaded, for the model
   * `mpcRobotModel` of `modelSettings`; `mpcLinkFactory` may still have made
   * no link, which Create() checks.
   */
  WBMpcMrtJointController(
      const ::robot::model::RobotDescription& robotDescription,
      const ModelSettings& modelSettings,
      const WBAccelMpcRobotModel<scalar_t>& mpcRobotModel,
      const MpcLinkFactory& mpcLinkFactory,
      PinocchioInterface pinocchioInterface,
      std::string pdGainsFile,
      JointPdGainsSource::Initial initialPdGains,
      std::shared_ptr<const StateManifold> stateManifold,
      std::unique_ptr<RealtimeRigidBodyDynamics> rigidBodyDynamics);

  // MrtPolicyFormulation, called by core_ on the control thread.

  /** The whole-body state [q, v] of the measurement, and a zero input. */
  void writeMpcObservation(const ::robot::model::RobotState& robotState,
                           SystemObservation& observation) override;
  /**
   * The MPC joints' action of the evaluated policy: the planned joint angles
   * and velocities, and the feedforward of the free-base inverse dynamics
   * (RealtimeRigidBodyDynamics::freeBaseJointTorques()) of the planned state,
   * joint accelerations and gated contact wrenches. Allocation-free.
   */
  void fillPolicyAction(
      const vector_t& mpcPolicyState,
      const vector_t& mpcPolicyInput,
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction) override;
  /**
   * WB_MPC before its first policy: the observed state held with the input that
   * carries the robot's weight on the feet measured in contact (none: the base
   * is held by the gantry), written into `mpcPolicyState` and `mpcPolicyInput`
   * and reported as the latest policy input, and the MPC joints' action with
   * the base-held inverse dynamics of that input
   * (RealtimeRigidBodyDynamics::heldBaseJointTorques()) about their measured
   * positions. Allocation-free.
   */
  void fillWeightCompensationAction(
      const ::robot::model::RobotState& robotState,
      vector_t& mpcPolicyState,
      vector_t& mpcPolicyInput,
      ::robot::model::RobotJointAction& robotJointAction) override;
  /** Nothing of the formulation is keyed on the observation time. */
  void onClockRewind() override {}

  /**
   * The target the MPC restarts from after a reset: the observed pose held
   * still and upright, over two nodes two seconds apart, with the input that
   * carries the weight on both feet. The reset target of the MPC link, called
   * on the thread that serves resets.
   */
  TargetTrajectories currentObservationToResetTrajectory(
      const SystemObservation& currentObservation);

  /** Writes the Pinocchio configuration of the whole-body `state`, its
   * quaternion safely normalized, into policyCoordinates_. */
  void fillPolicyCoordinates(const vector_t& state);

  // The shared part of the controller: the MPC link, the PD gains, the
  // measured contact state, the modes and the control cycle. First, so that
  // its link is destroyed last; the destructor stops the link before anything
  // its reset target reads goes away.
  MrtJointControllerCore core_;

  PinocchioInterface pinocchioInterface_;
  WBAccelMpcRobotModel<scalar_t> mpcRobotModel_;

  // Workspaces of the control thread, sized by the constructor, so that a cycle
  // allocates nothing in them.
  vector_t mpcJointPositions_;   ///< the MPC joints' measured positions
                                 ///< (writeMpcObservation())
  vector_t mpcJointVelocities_;  ///< and velocities
  vector_t policyCoordinates_;   ///< the Pinocchio configuration q of a planned
                                 ///< or observed state (nq)
  /// The world-frame wrench of every contact the feedforward applies (the gated
  /// policy wrenches, or the weight compensation), one per contact, sized at
  /// construction.
  ContactArray<vector6_t> wrenchContactsEwrtWorld_;
};

}  // namespace ocs2::legged
