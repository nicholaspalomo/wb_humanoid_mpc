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

#include "pinocchio/fwd.hpp"  // forward declarations must be included first.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/reference/TargetTrajectories.h"
#include "ocs2_mpc/MPC_Settings.h"
#include "ocs2_mpc/SystemObservation.h"
#include "ocs2_mpc_test/ScriptedMpc.h"

#include "legged_centroidal_mpc/CentroidalMpcInterface.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"
#include "legged_mpc_ipc/MpcMessageConversions.h"
#include "legged_mpc_ipc/MpcServer.h"
#include "legged_mpc_msgs/fsm_state.pb.h"
#include "legged_mpc_msgs/loop_timing.pb.h"
#include "legged_mpc_msgs/robot_state_sample.pb.h"
#include "legged_nmpc/legged_common_mpc_app/robot/test/ChildProcess.h"
#include "legged_nmpc/legged_common_mpc_app/robot/test/LoopbackNetwork.h"
#include "legged_nmpc/legged_common_mpc_app/robot/test/ScriptedOperator.h"
#include "robot_ipc/Bus.h"
#include "robot_ipc/NetworkConfig.h"
#include "robot_model/RobotDescription.h"
#include "robot_runtime/robot_core/test/TestSupport.h"

/*
 * The robot binary end to end, in the topology the hardware runs:
 * legged_centroidal_mpc_robot is started as its own process (the MuJoCo
 * backend without a viewer, on the DRC Atlas files, the remote MPC link), and
 * the test plays the laptop: an MpcServer around a scripted MPC, and an
 * operator, on a loopback network file of its own. The robot comes up in
 * ZERO_TORQUE on the gantry and streams observations; the operator takes it
 * through JOINT_PD into WB_MPC; the policy of the MPC (the robot held where it
 * is, with one joint offset so that its action can be told from JOINT_PD's)
 * reaches the joint targets; the loop holds its period; and when the MPC side
 * goes away the link is lost and the controller holds the robot with the
 * JOINT_PD action, while the mode stays WB_MPC. SIGTERM stops the process with
 * zero exit status.
 */

namespace ocs2::legged {
namespace {

constexpr char kRobotBinary[] =
    "legged_nmpc/legged_centroidal_mpc_app/legged_centroidal_mpc_robot";
constexpr char kAtlasTask[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/mpc/task.textproto";
constexpr char kAtlasReference[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/command/"
    "reference.textproto";
constexpr char kAtlasUrdf[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf";
constexpr char kAtlasScene[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.xml";
/** [rad] What the scripted MPC adds to the last joint of the model, so that its
 * action differs from JOINT_PD's. */
constexpr double kJointOffset = 0.1;
/** The modes of a biped's MPC: the contact combinations of its two feet. */
constexpr size_t kNumModes = 4;

using test_support::ChildProcess;
using test_support::createBus;
using test_support::ScriptedOperator;

/** The latest FSM state the operator received: a test failure and an empty
 * state when none has come. */
legged_mpc_msgs::FsmState fsmStateOf(const ScriptedOperator& remoteControl) {
  std::optional<legged_mpc_msgs::FsmState> state = remoteControl.fsmState();
  if (!state.has_value()) {
    ADD_FAILURE() << "the operator has received no FSM state";
    return legged_mpc_msgs::FsmState();
  }
  return *std::move(state);
}

/** The latest loop timing the operator received: a test failure and an empty
 * one when none has come. */
legged_mpc_msgs::LoopTiming timingOf(const ScriptedOperator& remoteControl) {
  std::optional<legged_mpc_msgs::LoopTiming> timing = remoteControl.timing();
  if (!timing.has_value()) {
    ADD_FAILURE() << "the operator has received no loop timing";
    return legged_mpc_msgs::LoopTiming();
  }
  return *std::move(timing);
}

/** The robot binary's command line on the DRC Atlas files and `networkFile`,
 * its viewer chosen by `viewerArgument`. */
std::vector<std::string> robotCommand(absl::string_view networkFile,
                                      absl::string_view viewerArgument) {
  return {kRobotBinary,
          "--robot_name=drc_atlas",
          absl::StrCat("--task_file=", kAtlasTask),
          absl::StrCat("--reference_file=", kAtlasReference),
          absl::StrCat("--urdf_file=", kAtlasUrdf),
          absl::StrCat("--mjcf_file=", kAtlasScene),
          absl::StrCat("--network_config=", networkFile),
          std::string(viewerArgument),
          "--realtime_cores=none",
          "--backend_cores=none"};
}

/** Writes a plot configuration to `path` whose mujoco_viewer is `viewer`,
 * replacing the file. */
void writePlotConfig(absl::string_view path, absl::string_view viewer) {
  std::ofstream(std::filesystem::path(path), std::ios::trunc) << absl::StrCat(
      "# proto-file: "
      "legged_nmpc/legged_rerun_viewer/proto/plot_config.proto\n",
      "# proto-message: legged_rerun_viewer_proto.PlotConfig\n",
      "mujoco_viewer: \"", viewer, "\"\n");
}

TEST(CentroidalMpcRobotEndToEnd,
     ReachesWbMpcAppliesThePolicyHoldsItsPeriodAndHoldsJointPdOnLinkLoss) {
  // The laptop's view of the model: the controller's dimensions, with no
  // optimal control problem built.
  absl::StatusOr<std::unique_ptr<CentroidalMpcInterface>> interface =
      CentroidalMpcInterface::CreateControllerModels(kAtlasTask, kAtlasUrdf,
                                                     kAtlasReference);
  ASSERT_TRUE(interface.ok()) << interface.status();
  const MpcRobotModelBase<scalar_t>& model =
      (*interface)->getEffectiveMpcRobotModel();
  const ipc::ModelDimensions dimensions{.stateDim = model.getStateDim(),
                                        .inputDim = model.getInputDim(),
                                        .numModes = kNumModes};
  const std::string offsetJoint =
      (*interface)->modelSettings().mpcModelJointNames.back();
  absl::StatusOr<robot::model::RobotDescription> descriptionOrStatus =
      robot::model::RobotDescription::Create(kAtlasUrdf);
  ASSERT_TRUE(descriptionOrStatus.ok()) << descriptionOrStatus.status();
  const robot::model::RobotDescription& description = *descriptionOrStatus;
  const size_t offsetJointIndex = description.getJointIndex(offsetJoint);

  // A network file of the test's own: the robot, the MPC and the operator on
  // free loopback ports.
  const std::string networkFile =
      (std::filesystem::path(std::getenv("TEST_TMPDIR")) / "network.textproto")
          .string();
  const absl::StatusOr<robot::ipc::NetworkConfig> network =
      test_support::writeLoopbackNetworkFile(networkFile,
                                             {"robot", "mpc", "operator"});
  ASSERT_TRUE(network.ok()) << network.status();

  // The MPC side: a scripted MPC that holds the robot where it solved from,
  // with the last joint offset.
  mpc::Settings settings;
  settings.timeHorizon_ = 1.0;
  settings.solutionTimeWindow_ = -1.0;
  std::unique_ptr<mpc_test::ScriptedMpc> mpc =
      std::make_unique<mpc_test::ScriptedMpc>(settings, dimensions.inputDim);
  // The JOINT_PD posture of the offset joint: the task file's initial state,
  // which the robot starts in.
  const vector_t initialJointAngles =
      model.getJointAngles((*interface)->getInitialState());
  const double nominal = initialJointAngles(initialJointAngles.size() - 1);
  const Eigen::Index offsetIndex =
      static_cast<Eigen::Index>(dimensions.stateDim) - 1;
  mpc->solver().setPlan([offsetIndex, nominal](scalar_t /*time*/,
                                               scalar_t /*initTime*/,
                                               const vector_t& initState) {
    vector_t state = initState;
    state(offsetIndex) = nominal + kJointOffset;
    return state;
  });
  std::unique_ptr<robot::ipc::Bus> mpcBus = createBus(*network, "mpc");
  ipc::MpcServer::Config serverConfig;
  serverConfig.dimensions = dimensions;
  serverConfig.mpcDesiredFrequency = 50.0;
  // The robot binary stamps its model layout, and refuses a policy of another,
  // an unstamped one included.
  serverConfig.modelFingerprint =
      modelLayoutFingerprint((*interface)->modelSettings());
  absl::StatusOr<std::unique_ptr<ipc::MpcServer>> server =
      ipc::MpcServer::Create(
          mpcBus.get(), mpc.get(),
          [](const SystemObservation& observation) {
            return TargetTrajectories({observation.time}, {observation.state},
                                      {observation.input});
          },
          serverConfig);
  ASSERT_TRUE(server.ok()) << server.status();

  // The operator.
  ScriptedOperator remoteControl(*network);
  ASSERT_TRUE(mpcBus->start().ok());
  ASSERT_TRUE((*server)->start().ok());
  remoteControl.start();

  // The robot.
  ChildProcess robot({kRobotBinary, "--robot_name=drc_atlas",
                      absl::StrCat("--task_file=", kAtlasTask),
                      absl::StrCat("--reference_file=", kAtlasReference),
                      absl::StrCat("--urdf_file=", kAtlasUrdf),
                      absl::StrCat("--mjcf_file=", kAtlasScene),
                      absl::StrCat("--network_config=", networkFile),
                      "--viewer=none", "--realtime_cores=none",
                      "--backend_cores=none"});
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return remoteControl.fsmState().has_value() || !robot.running();
      },
      absl::Seconds(60), test_support::kLoopbackPollPeriod));
  ASSERT_TRUE(robot.running()) << "the robot process exited on start-up";
  EXPECT_EQ(fsmStateOf(remoteControl).mode(), "ZERO_TORQUE");
  EXPECT_TRUE(fsmStateOf(remoteControl).gantry_locked());

  // The robot streams observations from ZERO_TORQUE on, and the MPC solves
  // them.
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return (*server)->statistics().policiesPublished > 5; },
      absl::Seconds(20), test_support::kLoopbackPollPeriod));

  ASSERT_TRUE(remoteControl.enterMode("JOINT_PD"));
  const uint64_t resetsBeforeEntry = (*server)->statistics().robotResetsServed;
  ASSERT_TRUE(remoteControl.enterMode("WB_MPC"));

  // The entry into WB_MPC resets the MPC from the robot as it is; the policy
  // solved after it is ramped in, and the offset joint's target leaves the
  // JOINT_PD posture for the MPC's.
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        return (*server)->statistics().robotResetsServed > resetsBeforeEntry;
      },
      absl::Seconds(10), test_support::kLoopbackPollPeriod));
  // The offset joint's target: its JOINT_PD posture plus the scripted offset
  // under the MPC's action (once the entry ramp, mpcEntryBlendTime, is over),
  // the posture itself under the JOINT_PD action.
  const absl::AnyInvocable<std::optional<double>(absl::string_view) const>
      offsetTarget = [&](absl::string_view mode) -> std::optional<double> {
    const std::optional<legged_mpc_msgs::RobotStateSample> sample =
        remoteControl.sample();
    if (!sample.has_value() || sample->control_mode() != mode) {
      return std::nullopt;
    }
    return sample->joint_position_targets(static_cast<int>(offsetJointIndex)) -
           nominal;
  };
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        const std::optional<double> offset = offsetTarget("WB_MPC");
        return offset.has_value() && std::abs(*offset - kJointOffset) < 0.01;
      },
      absl::Seconds(20), test_support::kLoopbackPollPeriod))
      << "the MPC's policy never reached the joint targets";
  ASSERT_TRUE(fsmStateOf(remoteControl).mpc_healthy());
  ASSERT_TRUE(remoteControl.timing().has_value());
  EXPECT_GE(timingOf(remoteControl).policy_age_s(), 0.0)
      << "a policy of the MPC is in use";

  // The loop holds its period: a few overruns and skipped periods at most, over
  // the run. A period lost to a late wake-up overruns nothing, so the
  // skipped periods are checked on their own.
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return remoteControl.timing().has_value() &&
               timingOf(remoteControl).cycles() > 1000;
      },
      absl::Seconds(20), test_support::kLoopbackPollPeriod));
  const legged_mpc_msgs::LoopTiming timing = timingOf(remoteControl);
  EXPECT_DOUBLE_EQ(timing.target_period_s(), 0.01)
      << "the shipped rate of the Atlas (mpc.mrt_desired_frequency 100 Hz)";
  EXPECT_LE(timing.overruns(), timing.cycles() / 100)
      << timing.overruns() << " overruns in " << timing.cycles() << " cycles";
  EXPECT_LE(timing.missed_periods(), timing.cycles() / 100)
      << timing.missed_periods() << " skipped periods in " << timing.cycles()
      << " cycles (latest wake-up " << timing.max_lateness_s() << " s late)";
  EXPECT_NEAR(timing.mean_period_s(), 0.01, 0.002);

  // The MPC side goes away: the link is lost after mpcLink.policyTimeout, the
  // controller holds the robot with the JOINT_PD action (the offset is gone
  // from the targets), and the mode stays WB_MPC.
  (*server)->stop();
  mpcBus->stop();
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return !fsmStateOf(remoteControl).mpc_healthy(); },
      absl::Seconds(10), test_support::kLoopbackPollPeriod))
      << "no link loss reported";
  EXPECT_EQ(fsmStateOf(remoteControl).mode(), "WB_MPC");
  EXPECT_TRUE(robot::waitUntil(
      [&]() {
        const std::optional<double> offset = offsetTarget("WB_MPC");
        return offset.has_value() && std::abs(*offset) < 1.0e-9;
      },
      absl::Seconds(10), test_support::kLoopbackPollPeriod))
      << "the robot was not held with the JOINT_PD action";

  EXPECT_EQ(robot.terminate(absl::Seconds(20)), 0)
      << "the robot process did not end cleanly on SIGTERM";
  remoteControl.stop();
}

TEST(CentroidalMpcRobotEndToEnd,
     AViewerListTheRegistryRefusesEndsTheStartWithAFailure) {
  // The viewer is chosen by name: an unknown one (vnc) and a list whose later
  // entry could never start (glfw cannot fail at start-up) end the process at
  // start-up with a failure, before the bus or the simulator comes up.
  const std::string networkFile =
      (std::filesystem::path(std::getenv("TEST_TMPDIR")) /
       "refused_network.textproto")
          .string();
  ASSERT_TRUE(test_support::writeLoopbackNetworkFile(
                  networkFile, {"robot", "mpc", "operator"})
                  .ok());
  for (const std::string& viewer :
       std::vector<std::string>{"--viewer=vnc", "--viewer=glfw,none"}) {
    ChildProcess robot(robotCommand(networkFile, viewer));
    EXPECT_TRUE(robot::waitUntil([&]() { return !robot.running(); },
                                 absl::Seconds(30),
                                 test_support::kLoopbackPollPeriod))
        << viewer << " was not refused";
    EXPECT_EQ(robot.terminate(absl::Seconds(5)), 1) << viewer;
  }
}

TEST(CentroidalMpcRobotEndToEnd,
     WithoutViewerTheMujocoViewerOfThePlotConfigurationStartsOrIsRefused) {
  // Without --viewer the robot reads its viewer from --plot_config. Two starts
  // that differ only in the file's mujoco_viewer show that it was read: "none"
  // comes up (the operator hears the robot in ZERO_TORQUE), the unknown "vnc"
  // ends the start with a failure. A robot that ignored the file would start
  // the same default viewer (web) both times, and both starts would end alike.
  const std::filesystem::path directory(std::getenv("TEST_TMPDIR"));
  const std::string networkFile =
      (directory / "plot_config_network.textproto").string();
  const absl::StatusOr<robot::ipc::NetworkConfig> network =
      test_support::writeLoopbackNetworkFile(networkFile,
                                             {"robot", "mpc", "operator"});
  ASSERT_TRUE(network.ok()) << network.status();
  const std::string plotConfig =
      (directory / "viewer_plot_config.textproto").string();

  writePlotConfig(plotConfig, /*viewer=*/"none");
  {
    ScriptedOperator remoteControl(*network);
    remoteControl.start();
    ChildProcess robot(
        robotCommand(networkFile, absl::StrCat("--plot_config=", plotConfig)));
    ASSERT_TRUE(robot::waitUntil(
        [&]() {
          return remoteControl.fsmState().has_value() || !robot.running();
        },
        absl::Seconds(60), test_support::kLoopbackPollPeriod));
    ASSERT_TRUE(robot.running())
        << "the robot did not start on the plot configuration's viewer none";
    EXPECT_EQ(fsmStateOf(remoteControl).mode(), "ZERO_TORQUE");
    EXPECT_EQ(robot.terminate(absl::Seconds(20)), 0)
        << "the robot process did not end cleanly on SIGTERM";
    remoteControl.stop();
  }

  writePlotConfig(plotConfig, /*viewer=*/"vnc");
  ChildProcess robot(
      robotCommand(networkFile, absl::StrCat("--plot_config=", plotConfig)));
  EXPECT_TRUE(robot::waitUntil([&]() { return !robot.running(); },
                               absl::Seconds(30),
                               test_support::kLoopbackPollPeriod))
      << "the plot configuration's viewer vnc was not refused";
  EXPECT_EQ(robot.terminate(absl::Seconds(5)), 1);
}

}  // namespace
}  // namespace ocs2::legged
