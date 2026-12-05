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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/BipedFeet.h"
#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc/mrt/ControllerEventSink.h"
#include "legged_common_mpc_app/robot/RobotBackendRegistry.h"
#include "legged_common_mpc_app/robot/RobotController.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"
#include "legged_mpc_msgs/fsm_command.pb.h"
#include "mujoco_sim_interface/MujocoSimInterface.h"
#include "robot_ipc/Bus.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

/** What the tests of the robot process share: the Atlas files, model settings
 * and backend options, headless simulators, the operator's FSM command and a
 * controller. */
namespace ocs2::legged::robot_test {

inline constexpr char kAtlasScene[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.xml";
inline constexpr char kAtlasUrdf[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf";
inline constexpr char kAtlasTask[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/mpc/task.textproto";
inline constexpr char kAtlasGains[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/controller/"
    "joint_pd_gains.textproto";

/**
 * The value of `optional`, or a T() and a test failure when it is empty: for a
 * test that reads a value it expects, so that no access is unchecked.
 */
template <typename T>
T valueOrFail(std::optional<T> optional) {
  if (!optional.has_value()) {
    ADD_FAILURE() << "expected a value, got nullopt";
    return T();
  }
  return *std::move(optional);
}

/** The robot description of the Atlas URDF (RobotDescription::Create()); the
 * test ends when it cannot be read. */
robot::model::RobotDescription atlasDescription();

/** The model settings of the Atlas's centroidal task file (kAtlasTask on
 * kAtlasUrdf); the test ends when they cannot be read. */
ModelSettings atlasModelSettings();

/**
 * The options of the `mujoco` backend on the Atlas scene: `description`'s robot
 * with its base at the standing height, the contacts of atlasModelSettings() in
 * their order, no visualizations and no viewer.
 */
RobotBackendOptions atlasBackendOptions(
    const robot::model::RobotDescription& description);

/**
 * Publishes `command` on operator/fsm_command of `operatorBus` every 20 ms, as
 * the GUI repeats it, until `done` holds (true) or 10 s pass (false).
 */
bool publishFsmCommandUntil(robot::ipc::Bus& operatorBus,
                            const legged_mpc_msgs::FsmCommand& command,
                            absl::FunctionRef<bool()> done);

/** A headless simulator on the Atlas scene, held by the gantry (weld) or not.
 */
std::unique_ptr<robot::mujoco_sim_interface::MujocoSimInterface>
makeHeadlessAtlas(bool gantryLocked);

/**
 * A RobotController that plans nothing: every active mode commands a joint PD
 * to the posture it is given (gravity is carried by the gantry in the tests),
 * ZERO_TORQUE no gain and no torque as the MRT controllers do, and it records
 * what the robot process passes to it. The realtime-thread methods are called
 * by the loop only; the getters below are for the test thread.
 */
class ScriptedRobotController final : public RobotController {
 public:
  void prepareCycle(absl::string_view controlMode,
                    absl::Span<const scalar_t> nominalJointPositions) override;
  void computeJointControlAction(
      const robot::model::RobotState& robotState,
      robot::model::RobotJointAction& jointAction) override;
  std::optional<ContactMask> plannedContactFlags() const override;
  /** The times setPlannedContactSwitchTimes() scripted; false until then. */
  bool plannedContactSwitchTimes(
      absl::Span<scalar_t> timeSinceSwitch,
      absl::Span<scalar_t> timeToSwitch) const override;
  const ContactMask& measuredContactFlags() const override {
    return measuredContactFlags_;
  }
  void requestMpcReset() override { resets_.fetch_add(1); }
  void requestMpcResetAndHold() override { resetsAndHolds_.fetch_add(1); }
  bool isMpcHealthy() const override { return healthy_.load(); }
  void setContactEstimator(std::shared_ptr<robot::model::ContactEstimator>
                               contactEstimator) override;
  const ContactWrenchGate::Config& contactWrenchGateConfig() const override {
    return gate_;
  }
  void setContactWrenchGateConfig(
      const ContactWrenchGate::Config& config) override;
  absl::Status setPdGains(const mpc_config::JointPdGainsFile& gains) override;
  void pollPdGainsFile() override { pdGainsPolls_.fetch_add(1); }
  void setEventSink(ControllerEventSink* absl_nullable eventSink) override {
    eventSink_.store(eventSink);
  }
  void startMpc(const robot::model::RobotState& /*initialState*/) override {
    started_.store(true);
  }
  bool policyReady() override { return true; }
  const std::vector<std::string>& robotJointNames() const override {
    return robotJointNames_;
  }

  // ---- The test thread.
  /** The joints the controller claims to be built for (robotJointNames()); none
   * until set. Before the loop runs. */
  void setRobotJointNames(std::vector<std::string> names) {
    robotJointNames_ = std::move(names);
  }
  void setHealthy(bool healthy) { healthy_.store(healthy); }
  /** Sets the size of the contact set measuredContactFlags() reports (two, a
   * biped's feet, until called), all inactive until an estimator says
   * otherwise; call before the loop runs. */
  void setNumContacts(size_t numContacts) {
    measuredContactFlags_ = ContactMask(numContacts);
  }
  /** The planned switch times plannedContactSwitchTimes() answers with from
   * now on, one per contact; empty: it answers false. Before the loop runs. */
  void setPlannedContactSwitchTimes(std::vector<scalar_t> timeSinceSwitch,
                                    std::vector<scalar_t> timeToSwitch) {
    plannedTimesSinceSwitch_ = std::move(timeSinceSwitch);
    plannedTimesToSwitch_ = std::move(timeToSwitch);
  }
  /**
   * Called at the end of every computeJointControlAction(), on the realtime
   * thread, with the number of the cycle (from 0): for a test that measures
   * that thread. Before the loop runs.
   */
  void setCycleHook(absl::AnyInvocable<void(uint64_t cycle)> hook) {
    cycleHook_ = std::move(hook);
  }
  /** The next computeJointControlAction() throws std::runtime_error(`message`).
   */
  void throwInNextCycle(std::string message);
  ControllerEventSink* absl_nullable eventSink() const {
    return eventSink_.load();
  }
  std::string mode() const;
  std::string contactEstimatorName() const;
  ContactWrenchGate::Config gate() const;
  uint64_t cycles() const { return cycles_.load(); }
  uint64_t resets() const { return resets_.load(); }
  uint64_t resetsAndHolds() const { return resetsAndHolds_.load(); }
  uint64_t pdGainsDocuments() const { return pdGainsDocuments_.load(); }
  uint64_t pdGainsPolls() const { return pdGainsPolls_.load(); }
  bool started() const { return started_.load(); }
  /** The posture handed over with the newest cycle. */
  std::vector<scalar_t> nominal() const;
  /** The base position [m, world] and linear velocity [m/s, base frame] of the
   * state of the newest cycle. */
  vector3_t getPosBaseRtWorldEwrtWorld() const;
  vector3_t getLinvelBaseRtWorldEwrtBase() const;

 private:
  mutable absl::Mutex mutex_;
  std::string mode_ ABSL_GUARDED_BY(mutex_);
  std::string contactEstimatorName_ ABSL_GUARDED_BY(mutex_);
  std::vector<scalar_t> nominal_ ABSL_GUARDED_BY(mutex_);
  vector3_t posBaseRtWorldEwrtWorld_ ABSL_GUARDED_BY(mutex_) =
      vector3_t::Zero();
  vector3_t linvelBaseRtWorldEwrtBase_ ABSL_GUARDED_BY(mutex_) =
      vector3_t::Zero();
  ContactWrenchGate::Config gate_;
  std::shared_ptr<robot::model::ContactEstimator> contactEstimator_;
  // [s] What plannedContactSwitchTimes() answers with; empty: false.
  std::vector<scalar_t> plannedTimesSinceSwitch_;
  std::vector<scalar_t> plannedTimesToSwitch_;
  // The two feet of the biped robots the tests run, unless setNumContacts()
  // says otherwise.
  ContactMask measuredContactFlags_ =
      ContactMask(/*numContacts=*/static_cast<size_t>(kBipedFootCount));
  std::vector<bool> estimatedFlags_;
  std::atomic<bool> healthy_{true};
  std::atomic<bool> started_{false};
  std::atomic<ControllerEventSink* absl_nullable> eventSink_{nullptr};
  std::string throwMessage_;  // written before throwInNextCycle_ is set
  std::atomic<bool> throwInNextCycle_{false};
  std::atomic<uint64_t> cycles_{0};
  std::atomic<uint64_t> resets_{0};
  std::atomic<uint64_t> resetsAndHolds_{0};
  std::atomic<uint64_t> pdGainsDocuments_{0};
  std::atomic<uint64_t> pdGainsPolls_{0};
  std::vector<std::string> robotJointNames_;
  absl::AnyInvocable<void(uint64_t cycle)> cycleHook_;
};

}  // namespace ocs2::legged::robot_test
