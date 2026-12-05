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

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc_app/robot/ContactSurfaceHeightSource.h"
#include "legged_common_mpc_app/robot/RemoteMpcLinkAdapter.h"
#include "legged_common_mpc_app/robot/RobotAppOptions.h"
#include "legged_common_mpc_app/robot/RobotBackendRegistry.h"
#include "legged_common_mpc_app/robot/RobotConfigDirectory.h"
#include "legged_common_mpc_app/robot/RobotConfigurationCheck.h"
#include "legged_common_mpc_app/robot/RobotProcess.h"
#include "legged_common_mpc_app/robot/RobotProcessSettings.h"
#include "legged_mpc_config/contacts_config.nproto.h"
#include "legged_mpc_config/task_file.nproto.h"
#include "legged_multi_contact/plan/multi_contact_plan.nproto.h"
#include "legged_state_estimator/ContactKinematics.h"
#include "legged_state_estimator/StateEstimator.h"
#include "legged_state_estimator/StateEstimatorRegistry.h"
#include "robot_model/ContactEstimatorRegistry.h"
#include "robot_model/RobotDescription.h"

/**
 * The steps of a robot binary's set-up that do not depend on its formulation,
 * shared by the setUpRobot() of legged_centroidal_mpc_robot and
 * legged_wb_mpc_robot, which keep their formulation's models, controller and
 * checks. For the main thread, before the start.
 */
namespace ocs2::legged {

/** What a set-up reads of a robot configuration's files, once. */
struct RobotConfiguration {
  // The task file's write time, taken before it was read
  // (RobotProcess::Config::taskFileReadAt).
  std::optional<std::filesystem::file_time_type> taskFileReadAt;
  RobotConfigFiles files;
  // model_settings.robot_name of the bundled task file (bundledRobotName()):
  // what every stored and saved one must be.
  std::string bundledRobotName;
  // The robot process's settings of the task file.
  RobotProcessSettings settings;
};

/** Returns the configuration of the files of `directory`
 * (RobotConfigDirectory::files()); errors report the file. */
absl::StatusOr<RobotConfiguration> loadRobotConfiguration(
    const RobotConfigDirectory& directory);

/**
 * Returns the checks a save is held to and the set-up runs
 * (checkRobotConfiguration()) on the robot being set up: the robot `robotName`,
 * the joints of `modelSettings` (which the PD gains file may name), the backend
 * --backend names with `backendOptions`, and the backend's contact estimators
 * `contactEstimators`, which the context keeps: they must outlive it. The
 * formulation adds its own check
 * (RobotConfigurationCheckContext::checkFormulation).
 */
RobotConfigurationCheckContext robotConfigurationCheckContext(
    const RobotAppOptions& options,
    std::string robotName,
    const ModelSettings& modelSettings,
    const RobotBackendOptions& backendOptions,
    const robot::model::ContactEstimatorRegistry* absl_nonnull
    contactEstimators);

/**
 * Returns the hooks of the robot process: the viewer annotations and the
 * statistics of the MPC link `remoteLink` (kept: the controller that owns it
 * outlives the process), and the check of a save against the stored files
 * `storedFiles` with `context` (checkConfigFileCandidate()).
 */
RobotProcess::Hooks robotProcessHooks(
    RemoteMpcLinkAdapter* absl_nonnull remoteLink,
    const RobotConfigDirectory::Files& storedFiles,
    RobotConfigurationCheckContext context);

/**
 * Returns the contact points of `modelSettings` in its contact order
 * (contactNames), for the leg kinematics of the `kalman` state estimator
 * (RobotProcess::Config::stateEstimatorContacts): the MPC's own contact points
 * on the links of the URDF `urdfFile`. Each contact is on the child link of its
 * parent joint (estimation::childLinkNamesOfJoints(), the URDF's root link for
 * estimation::kMpcRootJointName): a 3-DoF contact at its
 * posContactRtLinkEwrtLink, a 6-DoF contact at the center of its sole or
 * surface pad, contactCenterPointFromConfig() of `contacts` (the task file's
 * contacts block), which is where the MPC model's contact frame is. A rolling
 * contact is an estimation::ContactPointKind::kRolling point on its wheel link
 * at the wheel center, with the wheel radius, which the `kalman` estimator
 * refuses. Each point stores its contact's name. Parses the URDF once.
 *
 * @return InvalidArgument reporting a 6-DoF contact without a parent joint, the
 * errors of childLinkNamesOfJoints() and of contactCenterPointFromConfig().
 */
absl::StatusOr<std::vector<estimation::ContactPointSpec>>
stateEstimatorContacts(const ModelSettings& modelSettings,
                       const mpc_config::ContactsConfig& contacts,
                       absl::string_view urdfFile);

/**
 * Returns the context the robot process builds its state estimator from
 * (RobotProcess::Create()): the URDF `urdfFile`, the contact points `contacts`
 * (stateEstimatorContacts()), the robot `description`, which the context keeps
 * and which must outlive every estimator built from it, and the `kalman` noise
 * model of `settings`.
 */
estimation::StateEstimatorContext stateEstimatorContext(
    const RobotProcessSettings& settings,
    std::vector<estimation::ContactPointSpec> contacts,
    absl::string_view urdfFile,
    const robot::model::RobotDescription* absl_nonnull description);

/**
 * Builds the state estimator that `settings.stateEstimator` (the task file's
 * `state_estimator`) names in estimation::StateEstimatorRegistry from
 * `context` (stateEstimatorContext()), as the robot process builds it.
 *
 * @return the registry's error with its code, prefixed with "<taskFile>:
 * state_estimator: " ("the task file" for an empty `taskFile`).
 */
absl::StatusOr<std::unique_ptr<estimation::StateEstimator>>
createStateEstimator(const RobotProcessSettings& settings,
                     const estimation::StateEstimatorContext& context,
                     absl::string_view taskFile);

/**
 * Returns where the robot process takes the contacts' surface heights from for
 * the state estimator (RobotProcess::Config::contactSurfaceHeights): under
 * the task file `task`'s contact_schedule_source "multi_contact_plan", the
 * patches of `plan`, the plan the MPC tracks (PlannedSurfaceHeights over the
 * contacts of `modelSettings`); otherwise the flat ground at
 * settings.kalmanStateEstimator.nomPosContactRtWorldEwrtWorldZ
 * (FlatGroundSurfaceHeights). `plan` is read here and not retained; it may be
 * null when the task file tracks no plan.
 *
 * @return InvalidArgument for a multi_contact_plan task file without `plan`,
 * the errors of contactScheduleSourceFromConfig() and of
 * PlannedSurfaceHeights::Create().
 */
absl::StatusOr<std::unique_ptr<const ContactSurfaceHeightSource>>
contactSurfaceHeightSource(
    const mpc_config::TaskFile& task,
    const ModelSettings& modelSettings,
    const RobotProcessSettings& settings,
    const multi_contact::config::MultiContactPlan* absl_nullable plan);

/**
 * Returns the robot process's configuration as far as the options, the
 * directory and the configuration give it: the realtime thread's priority and
 * cores, the backend's cores, the settings, the task file watched (with the
 * time it was read at) and its identity, the robot of `modelSettings`, its URDF
 * and contact points (stateEstimatorContacts() of the task file's contacts
 * block, the leg kinematics of the `kalman` state estimator), the contacts'
 * surface heights (contactSurfaceHeightSource() with `plan`, the multi-contact
 * plan the MPC tracks or null) and the configuration store. The formulation
 * fills in the control rate, the initial state, the rest joints and the PD
 * gains file's check interval.
 *
 * @return the errors of stateEstimatorContacts() and of
 * contactSurfaceHeightSource(), prefixed with the task file.
 */
absl::StatusOr<RobotProcess::Config> robotProcessConfig(
    const RobotAppOptions& options,
    const RobotConfigDirectory& directory,
    const RobotConfiguration& configuration,
    const ModelSettings& modelSettings,
    const multi_contact::config::MultiContactPlan* absl_nullable plan);

}  // namespace ocs2::legged
