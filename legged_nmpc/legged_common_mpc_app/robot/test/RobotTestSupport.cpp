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

#include "legged_nmpc/legged_common_mpc_app/robot/test/RobotTestSupport.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/ContactMask.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/contact/ContactWrenchGate.h"
#include "legged_common_mpc/mrt/ControlMode.h"
#include "legged_common_mpc_app/robot/RobotBackendRegistry.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"
#include "legged_mpc_ipc/Topics.h"
#include "legged_mpc_msgs/fsm_command.pb.h"
#include "mujoco_sim_interface/MujocoSimInterface.h"
#include "mujoco_sim_interface/viewer/ViewerNames.h"
#include "robot_ipc/Bus.h"
#include "robot_model/ContactEstimator.h"
#include "robot_model/RobotDescription.h"
#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"
#include "robot_runtime/robot_core/test/TestSupport.h"

namespace ocs2::legged::robot_test {
namespace {

/** [m] The height of the standing Atlas's base. */
constexpr double kAtlasStandingPosBaseRtWorldEwrtWorldZ = 0.95;
/** How often the operator repeats an FSM command, as the GUI does. */
constexpr absl::Duration kFsmCommandRepeatPeriod = absl::Milliseconds(20);
/** How long the operator repeats an FSM command. */
constexpr absl::Duration kFsmCommandTimeout = absl::Seconds(10);

}  // namespace

robot::model::RobotDescription atlasDescription() {
  absl::StatusOr<robot::model::RobotDescription> description =
      robot::model::RobotDescription::Create(kAtlasUrdf);
  CHECK_OK(description.status());
  return *std::move(description);
}

ModelSettings atlasModelSettings() {
  absl::StatusOr<ModelSettings> modelSettings =
      ModelSettings::Create(kAtlasTask, kAtlasUrdf, "centroidal_mpc_",
                            /*verbose=*/false);
  CHECK_OK(modelSettings.status());
  return *std::move(modelSettings);
}

RobotBackendOptions atlasBackendOptions(
    const robot::model::RobotDescription& description) {
  const ModelSettings modelSettings = atlasModelSettings();
  RobotBackendOptions options;
  options.robotName = "drc_atlas";
  options.urdfFile = kAtlasUrdf;
  options.mjcfFile = kAtlasScene;
  options.initialState.emplace(description);
  options.initialState->setPosBaseRtWorldEwrtWorld(
      vector3_t(0.0, 0.0, kAtlasStandingPosBaseRtWorldEwrtWorldZ));
  options.contactFrameNames = modelSettings.contactNames;
  options.contactParentJointNames =
      modelSettings.contactParentJointNamesInContactOrder();
  options.numPointContacts = modelSettings.contactNames3DoF.size();
  options.simulator.visualizations = std::vector<std::string>{};
  options.viewer.names = {robot::mujoco_sim_interface::kNoViewerName};
  return options;
}

bool publishFsmCommandUntil(robot::ipc::Bus& operatorBus,
                            const legged_mpc_msgs::FsmCommand& command,
                            absl::FunctionRef<bool()> done) {
  return robot::waitUntil(
      [&]() {
        operatorBus.publish(ipc::topics::kOperatorFsmCommand, command)
            .IgnoreError();  // The next repetition publishes it again.
        absl::SleepFor(kFsmCommandRepeatPeriod);
        return done();
      },
      kFsmCommandTimeout);
}

std::unique_ptr<robot::mujoco_sim_interface::MujocoSimInterface>
makeHeadlessAtlas(bool gantryLocked) {
  robot::mujoco_sim_interface::MujocoSimConfig config;
  config.scenePath = kAtlasScene;
  config.viewer.names = {robot::mujoco_sim_interface::kNoViewerName};
  config.isGantryLocked = gantryLocked;
  config.gantryHold = "weld_constraint";
  absl::StatusOr<
      std::unique_ptr<robot::mujoco_sim_interface::MujocoSimInterface>>
      sim = robot::mujoco_sim_interface::MujocoSimInterface::Create(config,
                                                                    kAtlasUrdf);
  CHECK_OK(sim.status());
  return *std::move(sim);
}

void ScriptedRobotController::prepareCycle(
    absl::string_view controlMode,
    absl::Span<const scalar_t> nominalJointPositions) {
  absl::MutexLock lock(mutex_);
  mode_.assign(controlMode.data(), controlMode.size());
  nominal_.assign(nominalJointPositions.begin(), nominalJointPositions.end());
}

void ScriptedRobotController::throwInNextCycle(std::string message) {
  throwMessage_ = std::move(message);
  throwInNextCycle_.store(true);
}

void ScriptedRobotController::computeJointControlAction(
    const robot::model::RobotState& robotState,
    robot::model::RobotJointAction& jointAction) {
  if (throwInNextCycle_.exchange(false)) {
    throw std::runtime_error(throwMessage_);
  }
  {
    absl::MutexLock lock(mutex_);
    posBaseRtWorldEwrtWorld_ = robotState.getPosBaseRtWorldEwrtWorld();
    linvelBaseRtWorldEwrtBase_ = robotState.getLinvelBaseRtWorldEwrtBase();
    const bool zeroJointTorque = mode_ == control_mode::kZeroJointTorque;
    for (size_t joint = 0; joint < nominal_.size(); ++joint) {
      std::optional<robot::model::JointAction>& action = jointAction.at(joint);
      if (!action.has_value()) continue;
      action->q_des = nominal_[joint];
      action->qd_des = 0.0;
      action->kp = zeroJointTorque ? 0.0 : 100.0;
      action->kd = zeroJointTorque ? 0.0 : 5.0;
      action->feed_forward_effort = 0.0;
    }
  }
  if (contactEstimator_ != nullptr) {
    contactEstimator_->estimateContactFlags(robotState, estimatedFlags_);
    for (size_t contact = 0; contact < measuredContactFlags_.size() &&
                             contact < estimatedFlags_.size();
         ++contact) {
      measuredContactFlags_.set(contact, estimatedFlags_[contact]);
    }
  }
  const uint64_t cycle = cycles_.fetch_add(1);
  if (cycleHook_) cycleHook_(cycle);
}

std::optional<ContactMask> ScriptedRobotController::plannedContactFlags()
    const {
  return std::nullopt;
}

bool ScriptedRobotController::plannedContactSwitchTimes(
    absl::Span<scalar_t> timeSinceSwitch,
    absl::Span<scalar_t> timeToSwitch) const {
  if (plannedTimesSinceSwitch_.empty()) return false;
  for (size_t contact = 0;
       contact < plannedTimesSinceSwitch_.size() &&
       contact < plannedTimesToSwitch_.size() &&
       contact < timeSinceSwitch.size() && contact < timeToSwitch.size();
       ++contact) {
    timeSinceSwitch[contact] = plannedTimesSinceSwitch_[contact];
    timeToSwitch[contact] = plannedTimesToSwitch_[contact];
  }
  return true;
}

void ScriptedRobotController::setContactEstimator(
    std::shared_ptr<robot::model::ContactEstimator> contactEstimator) {
  contactEstimator_ = std::move(contactEstimator);
  absl::MutexLock lock(mutex_);
  contactEstimatorName_ = contactEstimator_ != nullptr
                              ? contactEstimator_->getName()
                              : std::string();
}

void ScriptedRobotController::setContactWrenchGateConfig(
    const ContactWrenchGate::Config& config) {
  absl::MutexLock lock(mutex_);
  gate_ = config;
}

absl::Status ScriptedRobotController::setPdGains(
    const mpc_config::JointPdGainsFile& /*gains*/) {
  pdGainsDocuments_.fetch_add(1);
  return absl::OkStatus();
}

std::string ScriptedRobotController::mode() const {
  absl::MutexLock lock(mutex_);
  return mode_;
}

std::string ScriptedRobotController::contactEstimatorName() const {
  absl::MutexLock lock(mutex_);
  return contactEstimatorName_;
}

ContactWrenchGate::Config ScriptedRobotController::gate() const {
  absl::MutexLock lock(mutex_);
  return gate_;
}

vector3_t ScriptedRobotController::getPosBaseRtWorldEwrtWorld() const {
  absl::MutexLock lock(mutex_);
  return posBaseRtWorldEwrtWorld_;
}

vector3_t ScriptedRobotController::getLinvelBaseRtWorldEwrtBase() const {
  absl::MutexLock lock(mutex_);
  return linvelBaseRtWorldEwrtBase_;
}

std::vector<scalar_t> ScriptedRobotController::nominal() const {
  absl::MutexLock lock(mutex_);
  return nominal_;
}

}  // namespace ocs2::legged::robot_test
