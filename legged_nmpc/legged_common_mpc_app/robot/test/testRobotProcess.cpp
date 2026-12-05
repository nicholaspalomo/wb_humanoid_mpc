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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "gtest/gtest.h"

#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/config/OperatorPayloadChecks.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc_app/robot/ConfigFileStore.h"
#include "legged_common_mpc_app/robot/RobotBackend.h"
#include "legged_common_mpc_app/robot/RobotBackendRegistry.h"
#include "legged_common_mpc_app/robot/RobotProcess.h"
#include "legged_common_mpc_app/robot/RobotProcessSettings.h"
#include "legged_common_mpc_app/robot/config/robot/RobotProcessSettingsFromConfig.h"
#include "legged_mpc_config/joint_pd_gains_file.pb.h"
#include "legged_mpc_config/joint_pd_gains_update.pb.h"
#include "legged_mpc_config/mpc_parameter_update.pb.h"
#include "legged_mpc_config/task_file.nproto.h"
#include "legged_mpc_config/task_file.nproto.pb.h"
#include "legged_mpc_config/task_file.pb.h"
#include "legged_mpc_ipc/Topics.h"
#include "legged_mpc_msgs/config_file_kind.nproto.h"
#include "legged_mpc_msgs/config_file_kind.pb.h"
#include "legged_mpc_msgs/config_file_save.pb.h"
#include "legged_mpc_msgs/config_file_save_status.pb.h"
#include "legged_mpc_msgs/fsm_command.pb.h"
#include "legged_mpc_msgs/fsm_state.pb.h"
#include "legged_mpc_msgs/loop_timing.pb.h"
#include "legged_mpc_msgs/robot_state_sample.pb.h"
#include "legged_nmpc/legged_common_mpc/test/support/TestFiles.h"
#include "legged_nmpc/legged_common_mpc_app/robot/test/RobotTestSupport.h"
#include "nproto/Textproto.h"
#include "robot_ipc/Delivery.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/ContactEstimatorRegistry.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotHWInterfaceBase.h"
#include "robot_model/RobotState.h"
#include "robot_runtime/robot_core/test/TestSupport.h"
#include "robot_runtime/robot_ipc/test/TestNetwork.h"

/*
 * The robot process end to end without an MPC: a scripted controller, the
 * headless MuJoCo backend and a loopback bus with an operator on it. The
 * operator's commands switch the mode on the realtime thread; robot/fsm_state,
 * robot/state and robot/loop_timing come out of the communication thread;
 * controller settings from the bus and from the task file reach the controller;
 * the gantry's discontinuities reset it; the period holds; and stop() ends
 * everything. A save on operator/config_save is stored and applied by the task
 * file's watcher, and an MPC parameter update of another configuration installs
 * nothing.
 */

namespace ocs2::legged {
namespace {

/** What the operator receives from the robot. */
class OperatorView {
 public:
  void onFsmState(const legged_mpc_msgs::FsmState& state) {
    absl::MutexLock lock(mutex_);
    fsmStates_.push_back(state);
  }
  void onState(const legged_mpc_msgs::RobotStateSample& sample) {
    absl::MutexLock lock(mutex_);
    samples_.push_back(sample);
  }
  void onLoopTiming(const legged_mpc_msgs::LoopTiming& timing) {
    absl::MutexLock lock(mutex_);
    timings_.push_back(timing);
  }
  std::optional<legged_mpc_msgs::FsmState> lastFsmState() const {
    absl::MutexLock lock(mutex_);
    if (fsmStates_.empty()) return std::nullopt;
    return fsmStates_.back();
  }
  std::optional<legged_mpc_msgs::RobotStateSample> lastSample() const {
    absl::MutexLock lock(mutex_);
    if (samples_.empty()) return std::nullopt;
    return samples_.back();
  }
  std::optional<legged_mpc_msgs::LoopTiming> lastTiming() const {
    absl::MutexLock lock(mutex_);
    if (timings_.empty()) return std::nullopt;
    return timings_.back();
  }
  size_t numSamples() const {
    absl::MutexLock lock(mutex_);
    return samples_.size();
  }

 private:
  mutable absl::Mutex mutex_;
  std::vector<legged_mpc_msgs::FsmState> fsmStates_ ABSL_GUARDED_BY(mutex_);
  std::vector<legged_mpc_msgs::RobotStateSample> samples_
      ABSL_GUARDED_BY(mutex_);
  std::vector<legged_mpc_msgs::LoopTiming> timings_ ABSL_GUARDED_BY(mutex_);
};

class RobotProcessTest : public ::testing::Test {
 protected:
  void SetUp() override {
    taskFile_ = testTmpPath("task.textproto");
    writeTaskFile("robot_state");

    description_ = std::make_unique<robot::model::RobotDescription>(
        robot_test::atlasDescription());
    controller_.setRobotJointNames(description_->getJointNames());
    const RobotBackendOptions options =
        robot_test::atlasBackendOptions(*description_);
    initialState_ = options.initialState;
    ASSERT_TRUE(initialState_.has_value());
    absl::StatusOr<std::unique_ptr<RobotBackend>> backend =
        RobotBackendRegistry().create("mujoco", options);
    ASSERT_TRUE(backend.ok()) << backend.status();
    backend_ = *std::move(backend);
    backend_->registerContactEstimators(estimators_);

    robotBus_ = robot::ipc::createIsolatedTestBus(
        "robot", /*domainIndex=*/0, robot::ipc::kShortTestIoPollPeriod);
    operatorBus_ = robot::ipc::createIsolatedTestBus(
        "operator", /*domainIndex=*/0, robot::ipc::kShortTestIoPollPeriod);
    ASSERT_TRUE(operatorBus_
                    ->subscribe<legged_mpc_msgs::FsmState>(
                        ipc::topics::kRobotFsmState, robot::ipc::Delivery::kAll,
                        [this](const legged_mpc_msgs::FsmState& state) {
                          view_.onFsmState(state);
                        })
                    .ok());
    ASSERT_TRUE(
        operatorBus_
            ->subscribe<legged_mpc_msgs::RobotStateSample>(
                ipc::topics::kRobotState, robot::ipc::Delivery::kAll,
                [this](const legged_mpc_msgs::RobotStateSample& sample) {
                  view_.onState(sample);
                })
            .ok());
    ASSERT_TRUE(operatorBus_
                    ->subscribe<legged_mpc_msgs::LoopTiming>(
                        ipc::topics::kRobotLoopTiming,
                        robot::ipc::Delivery::kAll,
                        [this](const legged_mpc_msgs::LoopTiming& timing) {
                          view_.onLoopTiming(timing);
                        })
                    .ok());
  }

  void TearDown() override {
    if (process_ != nullptr) process_->stop();
    operatorBus_->stop();
  }

  void writeTaskFile(absl::string_view contactEstimator) {
    writeTestFile(taskFile_,
                  absl::StrCat("# proto-message: legged_mpc_config.TaskFile\n"
                               "contact_estimator: \"",
                               contactEstimator, "\"\n"));
  }

  RobotProcess::Config processConfig() {
    const absl::StatusOr<legged_mpc_config::TaskFile> message =
        nproto::ParseTextproto<legged_mpc_config::TaskFile>(
            "contact_estimator: \"robot_state\"\ntelemetry_sinks: "
            "\"bus\"\ntelemetry_frequency: 50\n",
            "test");
    EXPECT_TRUE(message.ok()) << message.status();
    mpc_config::TaskFile task;
    if (message.ok()) {
      EXPECT_TRUE(mpc_config::FromProto(*message, &task).ok());
    }
    absl::StatusOr<RobotProcessSettings> settings =
        robotProcessSettingsFromConfig(task);
    EXPECT_TRUE(settings.ok()) << settings.status();
    RobotProcess::Config config;
    config.controlFrequency = 500.0;
    config.settings = *settings;
    config.initialState = initialState_;
    config.taskFile = taskFile_;
    config.pdGainsFileCheckInterval = 50;
    config.loopTimingWindow = std::chrono::milliseconds(200);
    return config;
  }

  /** Publishes an FSM command until `done` holds (the subscription takes a
   * moment to reach the publisher). */
  bool command(absl::string_view name, absl::FunctionRef<bool()> done) {
    legged_mpc_msgs::FsmCommand message;
    message.set_command(name);
    message.set_sequence(++sequence_);
    return robot_test::publishFsmCommandUntil(*operatorBus_, message, done);
  }

  /** Publishes `message` on `topic` until `done` holds, as the GUI publishes
   * its tuning payloads. */
  template <typename Message>
  bool publishUntil(absl::string_view topic,
                    const Message& message,
                    absl::FunctionRef<bool()> done) {
    return robot::waitUntil(
        [&]() {
          operatorBus_->publish(topic, message).IgnoreError();
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          return done();
        },
        absl::Seconds(10));
  }

  std::string taskFile_;
  std::unique_ptr<robot::model::RobotDescription> description_;
  std::optional<robot::model::RobotState> initialState_;
  robot::model::ContactEstimatorRegistry estimators_;
  std::unique_ptr<RobotBackend> backend_;
  std::unique_ptr<robot::ipc::Bus> robotBus_;
  std::unique_ptr<robot::ipc::Bus> operatorBus_;
  robot_test::ScriptedRobotController controller_;
  std::unique_ptr<RobotProcess> process_;
  OperatorView view_;
  uint64_t sequence_ = 0;
};

TEST_F(RobotProcessTest, RunsTheLoopAndServesTheOperator) {
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  EXPECT_EQ(controller_.contactEstimatorName(), "RobotStateContactEstimator")
      << "the task file's estimator is installed";
  ASSERT_FALSE(process_->start().ok()) << "the bus must run first";
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());

  absl::StatusOr<std::unique_ptr<RobotProcess>> again =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  EXPECT_EQ(again.status().code(), absl::StatusCode::kFailedPrecondition)
      << "a running bus takes no more subscriptions";

  ASSERT_TRUE(process_->start().ok());
  EXPECT_TRUE(controller_.started());
  ASSERT_TRUE(robot::waitUntil([&]() { return controller_.cycles() > 50; },
                               absl::Seconds(10)));
  EXPECT_EQ(controller_.mode(), "ZERO_TORQUE");

  // The state is republished at 2 Hz, so a subscriber that joined late still
  // learns it.
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return view_.lastFsmState().has_value(); }, absl::Seconds(10)));
  EXPECT_EQ(robot_test::valueOrFail(view_.lastFsmState()).mode(),
            "ZERO_TORQUE");
  EXPECT_TRUE(robot_test::valueOrFail(view_.lastFsmState()).gantry_locked());
  EXPECT_TRUE(robot_test::valueOrFail(view_.lastFsmState()).mpc_healthy());

  // An FSM command over the bus reaches the controller on the realtime thread,
  // and the state follows.
  ASSERT_TRUE(
      command("JOINT_PD", [&]() { return controller_.mode() == "JOINT_PD"; }));
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return view_.lastFsmState()
                   .value_or(legged_mpc_msgs::FsmState())
                   .mode() == "JOINT_PD";
      },
      absl::Seconds(10)));
  EXPECT_FALSE(backend_->simulator()->isZeroTorqueMode());

  // robot/state: every joint by name, at the telemetry rate.
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        const std::optional<legged_mpc_msgs::RobotStateSample> sample =
            view_.lastSample();
        return sample.has_value() && sample->control_mode() == "JOINT_PD";
      },
      absl::Seconds(10)));
  const legged_mpc_msgs::RobotStateSample sample =
      robot_test::valueOrFail(view_.lastSample());
  ASSERT_EQ(static_cast<size_t>(sample.joint_names_size()),
            description_->getNumJoints());
  for (size_t joint = 0; joint < description_->getNumJoints(); ++joint) {
    EXPECT_EQ(sample.joint_names(static_cast<int>(joint)),
              description_->getJointName(joint));
  }
  EXPECT_EQ(sample.joint_kp(0), 100.0) << "the action the controller computed";
  EXPECT_EQ(sample.contact_flags_size(), 2);

  // robot/loop_timing, once per window, and the loop keeps its period.
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return view_.lastTiming()
                   .value_or(legged_mpc_msgs::LoopTiming())
                   .cycles() > 200;
      },
      absl::Seconds(10)));
  const legged_mpc_msgs::LoopTiming timing =
      robot_test::valueOrFail(view_.lastTiming());
  EXPECT_DOUBLE_EQ(timing.target_period_s(), 0.002);
  EXPECT_NEAR(timing.mean_period_s(), 0.002, 0.0005);
  EXPECT_LE(timing.overruns(), timing.cycles() / 20)
      << "the loop overran " << timing.overruns() << " of " << timing.cycles()
      << " cycles";
  EXPECT_LE(timing.missed_periods(), timing.cycles() / 20)
      << "the loop skipped " << timing.missed_periods() << " periods";
  EXPECT_GE(timing.max_lateness_s(), 0.0);
  EXPECT_EQ(timing.telemetry_samples_dropped(), 0u);
  EXPECT_DOUBLE_EQ(timing.policy_age_s(), -1.0) << "no MPC link here";

  // Controller settings from the GUI (its whole task file) reach the controller
  // on the realtime thread.
  legged_mpc_config::MpcParameterUpdate parameters;
  parameters.mutable_task()->set_contact_estimator("always_in_contact");
  parameters.mutable_task()->mutable_contact_wrench_gate()->set_ramp_time(0.04);
  parameters.set_schema_fingerprint(mpcParameterUpdateSchemaFingerprint());
  ASSERT_TRUE(
      publishUntil(ipc::topics::kOperatorMpcParameters, parameters, [&]() {
        return controller_.contactEstimatorName() == "AlwaysInContactEstimator";
      }));
  EXPECT_DOUBLE_EQ(controller_.gate().rampTime, 0.04);
  // And from the task file, when it is saved: the full file, whose missing
  // contact_wrench_gate block is the instantaneous gate.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  writeTaskFile("robot_state");
  shiftWriteTime(taskFile_, std::chrono::seconds(1));
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return controller_.contactEstimatorName() ==
               "RobotStateContactEstimator";
      },
      absl::Seconds(10)));
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return controller_.gate().rampTime ==
               ContactWrenchGate::Config{}.rampTime;
      },
      absl::Seconds(10)))
      << "the file without a gate kept the GUI's";

  // PD gains from the GUI (its whole gains file, paired with its fingerprint)
  // and the gains file watcher.
  legged_mpc_config::JointPdGainsFile gains;
  gains.mutable_default_gains()->set_kp(10.0);
  gains.mutable_default_gains()->set_kd(1.0);
  legged_mpc_config::JointPdGainsUpdate update;
  *update.mutable_gains() = gains;
  update.set_schema_fingerprint(jointPdGainsFileSchemaFingerprint());
  EXPECT_TRUE(publishUntil(ipc::topics::kOperatorPdGains, update, [&]() {
    return controller_.pdGainsDocuments() > 0;
  }));
  EXPECT_TRUE(robot::waitUntil([&]() { return controller_.pdGainsPolls() > 0; },
                               absl::Seconds(10)));

  // The gantry: its release resets the MPC, its lock is a discontinuity that
  // resets and holds the controller and counts a controller reset in the state.
  ASSERT_TRUE(
      command("UNLOCK_GANTRY", [&]() { return controller_.resets() > 0; }));
  ASSERT_TRUE(command("LOCK_GANTRY",
                      [&]() { return controller_.resetsAndHolds() > 0; }));
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return view_.lastFsmState()
                   .value_or(legged_mpc_msgs::FsmState())
                   .controller_resets() == 1;
      },
      absl::Seconds(10)));
  EXPECT_TRUE(robot_test::valueOrFail(view_.lastFsmState()).gantry_locked());
  EXPECT_EQ(robot_test::valueOrFail(view_.lastFsmState()).mode(), "JOINT_PD");

  // The MPC's health is part of the state.
  controller_.setHealthy(false);
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return !view_.lastFsmState()
                    .value_or(legged_mpc_msgs::FsmState())
                    .mpc_healthy();
      },
      absl::Seconds(10)));

  // stop() ends the loop and the bus: nothing runs afterwards.
  process_->stop();
  const uint64_t cycles = controller_.cycles();
  const size_t samples = view_.numSamples();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(controller_.cycles(), cycles);
  EXPECT_EQ(view_.numSamples(), samples);
  EXPECT_FALSE(robotBus_->isRunning());
}

// A Save followed by more tuning within one poll period: the task-file watcher
// notices the saved file after the GUI's newer update, and that older edit must
// not undo it; a file written after the update is applied.
TEST_F(RobotProcessTest,
       ATaskFileSavedBeforeTheNewestMpcParametersDoesNotUndoThem) {
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());

  // The saved file specifies the estimator in use; applied over the update, it
  // would put it back.
  writeTaskFile("robot_state");
  shiftWriteTime(taskFile_, std::chrono::seconds(-5));
  legged_mpc_config::MpcParameterUpdate parameters;
  parameters.mutable_task()->set_contact_estimator("always_in_contact");
  parameters.set_schema_fingerprint(mpcParameterUpdateSchemaFingerprint());
  ASSERT_TRUE(
      publishUntil(ipc::topics::kOperatorMpcParameters, parameters, [&]() {
        return controller_.contactEstimatorName() == "AlwaysInContactEstimator";
      }));
  // Past two of the watcher's polls (kTaskFileCheckPeriod).
  std::this_thread::sleep_for(std::chrono::milliseconds(2500));
  EXPECT_EQ(controller_.contactEstimatorName(), "AlwaysInContactEstimator")
      << "the older saved file undid the newer update";

  writeTaskFile("robot_state");
  shiftWriteTime(taskFile_, std::chrono::seconds(2));
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return controller_.contactEstimatorName() ==
               "RobotStateContactEstimator";
      },
      absl::Seconds(10)))
      << "a file written after the update was not applied";
}

TEST_F(RobotProcessTest,
       RefusesAnUnknownContactEstimatorAndASinkItDoesNotKnow) {
  RobotProcess::Config config = processConfig();
  config.settings.contactEstimator = "magic";
  absl::StatusOr<std::unique_ptr<RobotProcess>> unknownEstimator =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  EXPECT_EQ(unknownEstimator.status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_NE(unknownEstimator.status().message().find("cheater_sim"),
            std::string::npos)
      << unknownEstimator.status().message();
  // It names the file and the field the operator edits.
  EXPECT_NE(unknownEstimator.status().message().find(
                absl::StrCat(taskFile_, ": contact_estimator: ")),
            std::string::npos)
      << unknownEstimator.status().message();

  std::unique_ptr<robot::ipc::Bus> otherBus = robot::ipc::createIsolatedTestBus(
      "robot", /*domainIndex=*/0, robot::ipc::kShortTestIoPollPeriod);
  RobotProcess::Config sinkConfig = processConfig();
  sinkConfig.settings.telemetrySinks = {"bus", "carrier_pigeon"};
  absl::StatusOr<std::unique_ptr<RobotProcess>> unknownSink =
      RobotProcess::Create(otherBus.get(), backend_.get(), &controller_,
                           &estimators_, std::move(sinkConfig));
  EXPECT_EQ(unknownSink.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(unknownSink.status().message().find("carrier_pigeon"),
            std::string::npos);
}

/** An estimator that breaks its contract: one flag, whatever the number of
 * contact points. */
class OneFlagContactEstimator final : public robot::model::ContactEstimator {
 public:
  void estimateContactFlags(const robot::model::RobotState& /*robotState*/,
                            std::vector<bool>& flags) override {
    flags.assign(1, true);
  }
  absl::string_view getName() const override {
    return "OneFlagContactEstimator";
  }
};

TEST_F(
    RobotProcessTest,
    RefusesAContactEstimatorWithoutOneFlagPerContactPointBeforeTheLoopCanInstallIt) {
  estimators_.add("one_flag", "one flag, whatever the robot",
                  [] { return std::make_shared<OneFlagContactEstimator>(); });
  RobotProcess::Config config = processConfig();
  config.settings.contactEstimator = "one_flag";
  absl::StatusOr<std::unique_ptr<RobotProcess>> refused =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  EXPECT_EQ(refused.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(
      refused.status().message().find("'one_flag' reports 1 contact flags"),
      std::string::npos)
      << refused.status();

  // A swap to it while the loop runs is refused on the communication thread;
  // the estimator in use stays. The refused Create() above registered nothing
  // on the bus.
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  const uint64_t cyclesBefore = controller_.cycles();
  const uint64_t rejectedBefore =
      process_->mailbox().statistics().controllerSettingsRejected;
  writeTaskFile("one_flag");
  shiftWriteTime(taskFile_, std::chrono::seconds(1));
  // The task file is checked once a second; the loop keeps running on the
  // estimator it had.
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return process_->mailbox().statistics().controllerSettingsRejected >
               rejectedBefore;
      },
      absl::Seconds(10)));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_GT(controller_.cycles(), cyclesBefore);
  EXPECT_EQ(controller_.contactEstimatorName(), "RobotStateContactEstimator")
      << "the refused estimator was installed";
}

TEST_F(RobotProcessTest, RefusesAControllerOfAnotherRobotBeforeStart) {
  robot_test::ScriptedRobotController otherRobot;
  std::vector<std::string> names = description_->getJointNames();
  std::swap(names.front(), names.back());
  otherRobot.setRobotJointNames(names);
  absl::StatusOr<std::unique_ptr<RobotProcess>> reordered =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &otherRobot,
                           &estimators_, processConfig());
  EXPECT_EQ(reordered.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(reordered.status().message().find("joint 0 of the controller is '" +
                                              names.front() + "'"),
            std::string::npos)
      << reordered.status();

  names.pop_back();
  otherRobot.setRobotJointNames(names);
  absl::StatusOr<std::unique_ptr<RobotProcess>> fewer =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &otherRobot,
                           &estimators_, processConfig());
  EXPECT_EQ(fewer.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(fewer.status().message().find(
                absl::StrCat("a robot of ", names.size(), " joints")),
            std::string::npos)
      << fewer.status();
  EXPECT_EQ(otherRobot.eventSink(), nullptr) << "nothing was set up";
}

/**
 * The MuJoCo backend, recording for every cycle whether the joint action
 * reached it and in which mode the controller computed it. Realtime thread; the
 * test reads after the loop has stopped.
 */
class RecordingBackend final : public RobotBackend {
 public:
  RecordingBackend(RobotBackend& backend,
                   const robot_test::ScriptedRobotController& controller)
      : backend_(backend), controller_(controller) {}

  absl::string_view name() const override { return backend_.name(); }
  robot::model::RobotHWInterfaceBase& hardware() override {
    return backend_.hardware();
  }
  const robot::model::RobotHWInterfaceBase& hardware() const override {
    return backend_.hardware();
  }
  absl::Status initialize() override { return backend_.initialize(); }
  absl::Status start(absl::Span<const int> cores) override {
    return backend_.start(cores);
  }
  bool acceptsJointAction() const override {
    const bool accepted = backend_.acceptsJointAction();
    absl::MutexLock lock(mutex_);
    if (accepted) acceptedInModes_.push_back(controller_.mode());
    return accepted;
  }
  void readMeasForceContactsEwrtWorld(
      ContactArray<vector3_t>& measForceContactsEwrtWorld) override {
    backend_.readMeasForceContactsEwrtWorld(measForceContactsEwrtWorld);
  }
  void enterSafeState() override {
    safeStates_.fetch_add(1);
    backend_.enterSafeState();
  }
  void registerContactEstimators(
      robot::model::ContactEstimatorRegistry& registry) const override {
    backend_.registerContactEstimators(registry);
  }
  void enableTorques() override { backend_.enableTorques(); }
  absl::string_view supervisorName() const override {
    return backend_.supervisorName();
  }
  robot::mujoco_sim_interface::MujocoSimInterface* absl_nullable simulator()
      override {
    return backend_.simulator();
  }

  /** The controller's mode of every cycle whose action reached the backend. */
  std::vector<std::string> acceptedInModes() const {
    absl::MutexLock lock(mutex_);
    return acceptedInModes_;
  }
  uint64_t safeStates() const { return safeStates_.load(); }

 private:
  RobotBackend& backend_;
  const robot_test::ScriptedRobotController& controller_;
  mutable absl::Mutex mutex_;
  mutable std::vector<std::string> acceptedInModes_ ABSL_GUARDED_BY(mutex_);
  std::atomic<uint64_t> safeStates_{0};
};

/**
 * A backend that is not a simulator but names the simulator's supervisor: the
 * MuJoCo backend behind RobotBackend's simulator(), which is nullptr.
 */
class NoSimulatorBackend final : public RobotBackend {
 public:
  explicit NoSimulatorBackend(RobotBackend& backend) : backend_(backend) {}

  absl::string_view name() const override { return "no_simulator"; }
  robot::model::RobotHWInterfaceBase& hardware() override {
    return backend_.hardware();
  }
  const robot::model::RobotHWInterfaceBase& hardware() const override {
    return backend_.hardware();
  }
  absl::Status initialize() override { return backend_.initialize(); }
  absl::Status start(absl::Span<const int> cores) override {
    return backend_.start(cores);
  }
  bool acceptsJointAction() const override {
    return backend_.acceptsJointAction();
  }
  void readMeasForceContactsEwrtWorld(
      ContactArray<vector3_t>& measForceContactsEwrtWorld) override {
    backend_.readMeasForceContactsEwrtWorld(measForceContactsEwrtWorld);
  }
  void enterSafeState() override { backend_.enterSafeState(); }
  void registerContactEstimators(
      robot::model::ContactEstimatorRegistry& registry) const override {
    backend_.registerContactEstimators(registry);
  }
  void enableTorques() override { backend_.enableTorques(); }
  absl::string_view supervisorName() const override {
    return backend_.supervisorName();
  }

 private:
  RobotBackend& backend_;
};

TEST_F(RobotProcessTest,
       RefusesTheSimulatorsSupervisorForABackendThatIsNotASimulator) {
  // A backend without a simulator runs on the `hardware` supervisor
  // (testHardwareSupervisor.cpp); one that names the simulator's is a
  // programming error of the backend, refused before anything starts.
  NoSimulatorBackend backend(*backend_);
  ASSERT_EQ(backend.simulator(), nullptr);
  absl::StatusOr<std::unique_ptr<RobotProcess>> created = RobotProcess::Create(
      robotBus_.get(), &backend, &controller_, &estimators_, processConfig());
  EXPECT_EQ(created.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(
      created.status().message().find("'no_simulator' is not a simulator"),
      std::string::npos)
      << created.status();
  EXPECT_NE(created.status().message().find("hardware"), std::string::npos)
      << created.status();
}

TEST_F(RobotProcessTest,
       RefusesAnUnknownStateEstimatorListingTheAvailableOnes) {
  RobotProcess::Config config = processConfig();
  config.settings.stateEstimator = "oracle";
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  EXPECT_EQ(created.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(created.status().message().find("state_estimator"),
            std::string::npos)
      << created.status();
  EXPECT_NE(created.status().message().find("ground_truth"), std::string::npos)
      << created.status();
  EXPECT_NE(created.status().message().find("kalman"), std::string::npos)
      << created.status();
}

TEST_F(RobotProcessTest,
       TheCycleThatSwitchesTheTorquesOnHandsTheBackendItsOwnAction) {
  // The cycle in which JOINT_PD switches the torques on computed the
  // ZERO_TORQUE action (no gain, no torque): the backend gets that one, at
  // once, instead of keeping the action latched before the torques went off -
  // here the JOINT_PD action of before, in the robot an MPC action with high
  // gains - in force for a control period.
  RecordingBackend recording(*backend_, controller_);
  absl::StatusOr<std::unique_ptr<RobotProcess>> created = RobotProcess::Create(
      robotBus_.get(), &recording, &controller_, &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  ASSERT_TRUE(robot::waitUntil([&]() { return controller_.cycles() > 20; },
                               absl::Seconds(10)));
  EXPECT_TRUE(recording.acceptedInModes().empty())
      << "nothing reaches the actuators while the torques are off";

  ASSERT_TRUE(
      command("JOINT_PD", [&]() { return controller_.mode() == "JOINT_PD"; }));
  ASSERT_TRUE(robot::waitUntil([&]() { return controller_.cycles() > 100; },
                               absl::Seconds(10)));
  ASSERT_TRUE(command("ZERO_TORQUE",
                      [&]() { return controller_.mode() == "ZERO_TORQUE"; }));
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return backend_->simulator()->isZeroTorqueMode(); },
      absl::Seconds(10)));
  const size_t acceptedBefore = recording.acceptedInModes().size();
  ASSERT_TRUE(
      command("JOINT_PD", [&]() { return controller_.mode() == "JOINT_PD"; }));
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return recording.acceptedInModes().size() > acceptedBefore + 5; },
      absl::Seconds(10)));
  process_->stop();

  const std::vector<std::string> accepted = recording.acceptedInModes();
  ASSERT_GT(accepted.size(), acceptedBefore);
  // Each switch-on is one cycle computed in ZERO_TORQUE whose action went out:
  // the first JOINT_PD command's and the second's. Without them the backend
  // would have kept the old action until the next cycle.
  EXPECT_EQ(accepted.front(), "ZERO_TORQUE") << "the first switch-on";
  EXPECT_EQ(accepted[acceptedBefore], "ZERO_TORQUE") << "the second switch-on";
  for (size_t index = acceptedBefore + 1; index < accepted.size(); ++index) {
    EXPECT_EQ(accepted[index], "JOINT_PD") << index;
  }
  EXPECT_GE(recording.safeStates(), 1u)
      << "stop() puts the backend in its safe state";
  EXPECT_TRUE(backend_->simulator()->isZeroTorqueMode());
}

TEST_F(RobotProcessTest,
       ACycleThatThrowsStopsTheLoopAndPutsTheBackendInItsSafeState) {
  RecordingBackend recording(*backend_, controller_);
  absl::StatusOr<std::unique_ptr<RobotProcess>> created = RobotProcess::Create(
      robotBus_.get(), &recording, &controller_, &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  ASSERT_TRUE(
      command("JOINT_PD", [&]() { return controller_.mode() == "JOINT_PD"; }));
  ASSERT_FALSE(backend_->simulator()->isZeroTorqueMode());

  controller_.throwInNextCycle("the backend's driver failed");
  ASSERT_TRUE(robot::waitUntil([&]() { return process_->faulted(); },
                               absl::Seconds(10)));
  const uint64_t cycles = controller_.cycles();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(controller_.cycles(), cycles) << "the loop ended";
  EXPECT_TRUE(backend_->simulator()->isZeroTorqueMode())
      << "the actuators are off: no action of the failed controller stays";
  EXPECT_EQ(recording.safeStates(), 1u);

  const absl::Status ended = process_->runUntilShutdown([]() { return false; });
  EXPECT_EQ(ended.code(), absl::StatusCode::kInternal);
  EXPECT_NE(ended.message().find("the backend's driver failed"),
            std::string::npos)
      << ended.message();
  EXPECT_FALSE(robotBus_->isRunning())
      << "runUntilShutdown() stops the process";
}

TEST_F(RobotProcessTest, TheControllerReportsThroughTheEventLog) {
  EXPECT_EQ(controller_.eventSink(), nullptr);
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  EXPECT_NE(controller_.eventSink(), nullptr)
      << "Create() hands the controller the process's realtime event log";
}

TEST_F(RobotProcessTest, RunUntilShutdownReturnsOkOnAShutdown) {
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  ASSERT_TRUE(robot::waitUntil([&]() { return controller_.cycles() > 10; },
                               absl::Seconds(10)));
  EXPECT_TRUE(process_->runUntilShutdown([]() { return true; }).ok());
  EXPECT_FALSE(process_->faulted());
}

TEST_F(RobotProcessTest,
       RunUntilShutdownReportsOnceTheLoopHasRunForTheGivenTime) {
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, processConfig());
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  int reports = 0;
  uint64_t cyclesAtReport = 0;
  const absl::Time stopAt = absl::Now() + absl::Milliseconds(400);
  EXPECT_TRUE(process_
                  ->runUntilShutdown([&]() { return absl::Now() >= stopAt; },
                                     absl::Milliseconds(100),
                                     [&]() {
                                       ++reports;
                                       cyclesAtReport = controller_.cycles();
                                     })
                  .ok());
  EXPECT_EQ(reports, 1);
  EXPECT_GT(cyclesAtReport, 0u) << "reported while the loop ran";
}

// The configuration identity of the robot process's task file in these tests.
constexpr char kTestTaskIdentity[] =
    "robot_models/test_robot/test_robot_mpc/config/mpc/task.textproto";

/** A save of the test's task file as the GUI sends it. */
legged_mpc_msgs::ConfigFileSave taskFileSave(absl::string_view text,
                                             uint64_t sequence) {
  legged_mpc_msgs::ConfigFileSave save;
  save.set_kind(legged_mpc_msgs::CONFIG_FILE_KIND_TASK);
  save.set_config_path(kTestTaskIdentity);
  save.set_schema_fingerprint(
      configFileSchemaFingerprint(msgs::ConfigFileKind::kTask));
  save.set_text(text);
  save.set_sequence(sequence);
  return save;
}

TEST_F(RobotProcessTest, ASaveOnTheBusIsStoredAndTheTaskFileWatcherAppliesIt) {
  RobotProcess::Config config = processConfig();
  // The test's task file is the store's copy.
  config.configStore.task = {
      .path = taskFile_, .identity = kTestTaskIdentity, .inPlacePath = ""};
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  std::optional<legged_mpc_msgs::ConfigFileSaveStatus> answer;
  absl::Mutex answerMutex;
  ASSERT_TRUE(operatorBus_
                  ->subscribe<legged_mpc_msgs::ConfigFileSaveStatus>(
                      ipc::topics::kRobotConfigSaveStatus,
                      robot::ipc::Delivery::kAll,
                      [&](const legged_mpc_msgs::ConfigFileSaveStatus& status) {
                        absl::MutexLock lock(answerMutex);
                        answer = status;
                      })
                  .ok());
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return controller_.contactEstimatorName() ==
               "RobotStateContactEstimator";
      },
      absl::Seconds(10)));

  // The GUI repeats the save until it hears the answer, as push_robot_config
  // does.
  const std::string saved =
      "# proto-message: legged_mpc_config.TaskFile\ncontact_estimator: "
      "\"always_in_contact\"\n";
  const legged_mpc_msgs::ConfigFileSave save =
      taskFileSave(saved, /*sequence=*/1);
  ASSERT_TRUE(publishUntil(ipc::topics::kOperatorConfigSave, save, [&]() {
    absl::MutexLock lock(answerMutex);
    return answer.has_value();
  }));
  {
    absl::MutexLock lock(answerMutex);
    if (!answer.has_value()) FAIL() << "the save was not answered";
    EXPECT_EQ(answer->result(),
              legged_mpc_msgs::ConfigFileSaveStatus::RESULT_SAVED)
        << answer->message();
    EXPECT_EQ(answer->stored_path(), taskFile_);
  }
  std::ifstream stored(taskFile_);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stored),
                        std::istreambuf_iterator<char>()),
            saved);
  // The task file's watcher sees the new file and applies its controller-side
  // settings, as for an edit.
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return controller_.contactEstimatorName() == "AlwaysInContactEstimator";
      },
      absl::Seconds(10)));
  EXPECT_GE(process_->configStore().statistics().saved, 1u);
}

TEST_F(RobotProcessTest,
       AnMpcParameterUpdateOfAnotherConfigurationInstallsNothing) {
  RobotProcess::Config config = processConfig();
  config.taskFileIdentity = kTestTaskIdentity;
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());

  // Another configuration of the robot (the same robot_name): refused before
  // its controller-side settings are taken.
  legged_mpc_config::MpcParameterUpdate other;
  other.mutable_task()->set_contact_estimator("always_in_contact");
  other.mutable_task()->mutable_contact_wrench_gate()->set_ramp_time(0.04);
  other.set_schema_fingerprint(mpcParameterUpdateSchemaFingerprint());
  other.set_config_path(
      "robot_models/test_robot/another_mpc/config/mpc/task.textproto");
  ASSERT_TRUE(publishUntil(ipc::topics::kOperatorMpcParameters, other, [&]() {
    return process_->mailbox().statistics().controllerSettingsRejected > 0;
  }));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(controller_.contactEstimatorName(), "RobotStateContactEstimator");
  EXPECT_EQ(process_->mailbox().statistics().controllerSettingsQueued, 0u);

  // The running configuration's own update is applied.
  legged_mpc_config::MpcParameterUpdate own = other;
  own.set_config_path(kTestTaskIdentity);
  EXPECT_TRUE(publishUntil(ipc::topics::kOperatorMpcParameters, own, [&]() {
    return controller_.contactEstimatorName() == "AlwaysInContactEstimator";
  }));
}

constexpr char kTestPdGainsIdentity[] =
    "robot_models/test_robot/test_robot_mpc/config/controller/"
    "joint_pd_gains.textproto";

TEST_F(RobotProcessTest,
       AJointPdGainsUpdateOfAnotherConfigurationInstallsNothing) {
  RobotProcess::Config config = processConfig();
  config.pdGainsFileIdentity = kTestPdGainsIdentity;
  absl::StatusOr<std::unique_ptr<RobotProcess>> created =
      RobotProcess::Create(robotBus_.get(), backend_.get(), &controller_,
                           &estimators_, std::move(config));
  ASSERT_TRUE(created.ok()) << created.status();
  process_ = *std::move(created);
  ASSERT_TRUE(robotBus_->start().ok());
  ASSERT_TRUE(operatorBus_->start().ok());
  ASSERT_TRUE(process_->start().ok());

  // Another configuration of the robot: refused before reaching the controller.
  legged_mpc_config::JointPdGainsUpdate other;
  other.mutable_gains()->mutable_default_gains()->set_kp(10.0);
  other.set_schema_fingerprint(jointPdGainsFileSchemaFingerprint());
  other.set_config_path(
      "robot_models/test_robot/another_mpc/config/controller/"
      "joint_pd_gains.textproto");
  ASSERT_TRUE(publishUntil(ipc::topics::kOperatorPdGains, other, [&]() {
    return process_->mailbox().statistics().pdGainsRejected > 0;
  }));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(controller_.pdGainsDocuments(), 0u);

  // The running configuration's own update is applied.
  legged_mpc_config::JointPdGainsUpdate own = other;
  own.set_config_path(kTestPdGainsIdentity);
  EXPECT_TRUE(publishUntil(ipc::topics::kOperatorPdGains, own, [&]() {
    return controller_.pdGainsDocuments() > 0;
  }));
}

}  // namespace
}  // namespace ocs2::legged
