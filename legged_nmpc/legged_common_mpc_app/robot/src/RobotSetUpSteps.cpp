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

#include "legged_common_mpc_app/robot/RobotSetUpSteps.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcFormulationConfig.h"
#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/config/ConfigFiles.h"
#include "legged_common_mpc/config/costs/ContactsFromConfig.h"
#include "legged_common_mpc/config/model/MpcFormulationFromConfig.h"
#include "legged_common_mpc/contact/ContactCenterPoint.h"
#include "legged_common_mpc_app/robot/ConfigFileStore.h"
#include "legged_common_mpc_app/robot/ContactSurfaceHeightSource.h"
#include "legged_common_mpc_app/robot/FlatGroundSurfaceHeights.h"
#include "legged_common_mpc_app/robot/PlannedSurfaceHeights.h"
#include "legged_common_mpc_app/robot/RemoteMpcLinkAdapter.h"
#include "legged_common_mpc_app/robot/RobotAppOptions.h"
#include "legged_common_mpc_app/robot/RobotBackendRegistry.h"
#include "legged_common_mpc_app/robot/RobotConfigDirectory.h"
#include "legged_common_mpc_app/robot/RobotConfigurationCheck.h"
#include "legged_common_mpc_app/robot/RobotProcess.h"
#include "legged_common_mpc_app/robot/RobotProcessSettings.h"
#include "legged_common_mpc_app/robot/RobotStartup.h"
#include "legged_common_mpc_app/robot/TaskFileWatcher.h"
#include "legged_common_mpc_app/robot/config/robot/RobotProcessSettingsFromConfig.h"
#include "legged_mpc_config/contacts_config.nproto.h"
#include "legged_mpc_config/task_file.nproto.h"
#include "legged_mpc_ipc/RemoteMpcLink.h"
#include "legged_mpc_msgs/loop_timing.pb.h"
#include "legged_mpc_msgs/viewer_annotations.nproto.h"
#include "legged_multi_contact/plan/multi_contact_plan.nproto.h"
#include "legged_state_estimator/ContactKinematics.h"
#include "legged_state_estimator/StateEstimator.h"
#include "legged_state_estimator/StateEstimatorRegistry.h"
#include "robot_model/ContactEstimatorRegistry.h"
#include "robot_model/RobotDescription.h"

namespace ocs2::legged {

absl::StatusOr<RobotConfiguration> loadRobotConfiguration(
    const RobotConfigDirectory& directory) {
  const RobotConfigDirectory::Files& files = directory.files();
  RobotConfiguration configuration;
  // The task file's write time first: a save while the process starts is
  // applied by the task file watcher's first poll.
  configuration.taskFileReadAt = TaskFileWatcher::writeTimeOf(files.taskFile);
  ASSIGN_OR_RETURN(configuration.files, loadRobotConfigFiles(files));
  ASSIGN_OR_RETURN(configuration.bundledRobotName, bundledRobotName(directory));
  absl::StatusOr<RobotProcessSettings> settings =
      robotProcessSettingsFromConfig(configuration.files.task);
  if (!settings.ok()) return withConfigFile(settings.status(), files.taskFile);
  configuration.settings = *std::move(settings);
  return configuration;
}

RobotConfigurationCheckContext robotConfigurationCheckContext(
    const RobotAppOptions& options,
    std::string robotName,
    const ModelSettings& modelSettings,
    const RobotBackendOptions& backendOptions,
    const robot::model::ContactEstimatorRegistry* absl_nonnull
    contactEstimators) {
  RobotConfigurationCheckContext context;
  context.robotName = std::move(robotName);
  context.mpcJointNames = modelSettings.mpcModelJointNames;
  context.otherJointNames = modelSettings.fixedJointNames;
  context.contactEstimators = contactEstimators;
  context.numContacts = modelSettings.numContacts();
  context.backendName = options.backend;
  context.backendOptions = backendOptions;
  return context;
}

RobotProcess::Hooks robotProcessHooks(
    RemoteMpcLinkAdapter* absl_nonnull remoteLink,
    const RobotConfigDirectory::Files& storedFiles,
    RobotConfigurationCheckContext context) {
  RobotProcess::Hooks hooks;
  hooks.takeViewerAnnotations =
      [remoteLink](msgs::ViewerAnnotations& annotations) {
        return remoteLink->remote().takeAnnotations(annotations);
      };
  hooks.fillLinkStatistics =
      [remoteLink](legged_mpc_msgs::LoopTiming& loopTiming) {
        const ipc::RemoteMpcLink::Statistics statistics =
            remoteLink->remote().statistics();
        loopTiming.set_stale_policies_dropped(statistics.stalePoliciesDropped);
        loopTiming.set_policy_age_s(statistics.policyAge);
      };
  hooks.validateConfigFile = [storedFiles, context = std::move(context)](
                                 const ConfigFileCandidate& candidate) {
    return checkConfigFileCandidate(storedFiles, candidate, context);
  };
  return hooks;
}

absl::StatusOr<std::vector<estimation::ContactPointSpec>>
stateEstimatorContacts(const ModelSettings& modelSettings,
                       const mpc_config::ContactsConfig& contacts,
                       absl::string_view urdfFile) {
  const std::vector<std::string> parentJoints =
      modelSettings.contactParentJointNamesInContactOrder();
  for (size_t contact = 0; contact < parentJoints.size(); ++contact) {
    if (parentJoints[contact].empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "[stateEstimatorContacts] the 6-DoF contact '",
          modelSettings.contactNames[contact],
          "' has no parent joint (model_settings.contact_parent_joint_names)"));
    }
  }
  ASSIGN_OR_RETURN(const std::vector<std::string> links,
                   estimation::childLinkNamesOfJoints(urdfFile, parentJoints));
  std::vector<estimation::ContactPointSpec> points;
  points.reserve(links.size());
  for (size_t contact = 0; contact < links.size(); ++contact) {
    // The MPC places each contact relative to its parent joint's frame, which
    // is the child link's: a 3-DoF contact at its own offset, a 6-DoF one at
    // its contact center, as addContactCenterFrames() puts it in the MPC
    // model. A point needs no rotation, so the pad's is not used.
    vector3_t posContactRtLinkEwrtLink = vector3_t::Zero();
    if (modelSettings.isPointContact(contact)) {
      posContactRtLinkEwrtLink =
          modelSettings.pointContacts[contact].posContactRtLinkEwrtLink;
    } else {
      ASSIGN_OR_RETURN(const ContactCenterPoint center,
                       contactCenterPointFromConfig(contacts, modelSettings,
                                                    static_cast<int>(contact)));
      posContactRtLinkEwrtLink = center.posContactRtLinkEwrtLink;
    }
    // A rolling contact is its wheel: the wheel link, the wheel center on it
    // and the radius, from which an estimator finds the lowest point (or
    // refuses the contact, as the Kalman estimator does).
    const bool rolling = modelSettings.isRollingContact(contact);
    points.push_back(estimation::ContactPointSpec{
        .linkName = links[contact],
        .posContactRtLinkEwrtLink = posContactRtLinkEwrtLink,
        .kind = rolling ? estimation::ContactPointKind::kRolling
                        : estimation::ContactPointKind::kFixed,
        .wheelRadius = rolling ? modelSettings.wheelRadius(contact) : 0.0,
        .contactName = modelSettings.contactNames[contact]});
  }
  return points;
}

estimation::StateEstimatorContext stateEstimatorContext(
    const RobotProcessSettings& settings,
    std::vector<estimation::ContactPointSpec> contacts,
    absl::string_view urdfFile,
    const robot::model::RobotDescription* absl_nonnull description) {
  return estimation::StateEstimatorContext{
      .urdfFile = std::string(urdfFile),
      .contacts = std::move(contacts),
      .description = description,
      .kalman = settings.kalmanStateEstimator};
}

absl::StatusOr<std::unique_ptr<estimation::StateEstimator>>
createStateEstimator(const RobotProcessSettings& settings,
                     const estimation::StateEstimatorContext& context,
                     absl::string_view taskFile) {
  absl::StatusOr<std::unique_ptr<estimation::StateEstimator>> estimator =
      estimation::StateEstimatorRegistry().create(settings.stateEstimator,
                                                  context);
  if (!estimator.ok()) {
    return absl::Status(
        estimator.status().code(),
        absl::StrCat(taskFile.empty() ? "the task file" : taskFile,
                     ": state_estimator: ", estimator.status().message()));
  }
  return estimator;
}

absl::StatusOr<std::unique_ptr<const ContactSurfaceHeightSource>>
contactSurfaceHeightSource(
    const mpc_config::TaskFile& task,
    const ModelSettings& modelSettings,
    const RobotProcessSettings& settings,
    const multi_contact::config::MultiContactPlan* absl_nullable plan) {
  ASSIGN_OR_RETURN(const ContactScheduleSource source,
                   contactScheduleSourceFromConfig(task));
  if (source != ContactScheduleSource::kMultiContactPlan) {
    return std::make_unique<const FlatGroundSurfaceHeights>(
        settings.kalmanStateEstimator.nomPosContactRtWorldEwrtWorldZ);
  }
  if (plan == nullptr) {
    return absl::InvalidArgumentError(
        "[contactSurfaceHeightSource] contact_schedule_source: "
        "\"multi_contact_plan\" needs the plan the MPC tracks, for the "
        "patches the state estimator's contacts stand on; none was loaded.");
  }
  ASSIGN_OR_RETURN(std::unique_ptr<PlannedSurfaceHeights> planned,
                   PlannedSurfaceHeights::Create(*plan, modelSettings));
  return std::unique_ptr<const ContactSurfaceHeightSource>(std::move(planned));
}

absl::StatusOr<RobotProcess::Config> robotProcessConfig(
    const RobotAppOptions& options,
    const RobotConfigDirectory& directory,
    const RobotConfiguration& configuration,
    const ModelSettings& modelSettings,
    const multi_contact::config::MultiContactPlan* absl_nullable plan) {
  RobotProcess::Config config;
  config.realtimePriority = options.realtimePriority;
  config.realtimeCores = options.realtimeCores;
  config.backendCores = options.backendCores;
  config.settings = configuration.settings;
  config.taskFile = directory.files().taskFile;
  config.taskFileReadAt = configuration.taskFileReadAt;
  config.robotName = modelSettings.robotName;
  config.taskFileIdentity = directory.taskFileIdentity();
  config.pdGainsFileIdentity = directory.pdGainsFileIdentity();
  config.configStore =
      configFileStoreConfig(directory, modelSettings.robotName);
  config.urdfFile = options.files.urdfFile;
  absl::StatusOr<std::vector<estimation::ContactPointSpec>> contacts =
      stateEstimatorContacts(modelSettings, configuration.files.task.contacts,
                             config.urdfFile);
  if (!contacts.ok()) {
    return withConfigFile(contacts.status(), directory.files().taskFile);
  }
  config.stateEstimatorContacts = *std::move(contacts);
  absl::StatusOr<std::unique_ptr<const ContactSurfaceHeightSource>> surfaces =
      contactSurfaceHeightSource(configuration.files.task, modelSettings,
                                 configuration.settings, plan);
  if (!surfaces.ok()) {
    return withConfigFile(surfaces.status(), directory.files().taskFile);
  }
  config.contactSurfaceHeights = *std::move(surfaces);
  return config;
}

}  // namespace ocs2::legged
