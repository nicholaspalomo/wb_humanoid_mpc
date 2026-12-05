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

#include <memory>
#include <string>
#include <utility>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/pinocchio_model/createPinocchioModel.h"
#include "legged_mpc_config/task_file.nproto.h"
#include "robot_core/ResourcePaths.h"

// The shipped centroidal DRC Atlas of the tests that need a robot's settings
// and Pinocchio model but no robot model package. The target :shipped_atlas
// brings its files into the runfiles.

namespace ocs2::legged {

// LINT.IfChange(shipped_atlas_files)
inline constexpr char kShippedAtlasTaskFile[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/mpc/task.textproto";
inline constexpr char kShippedAtlasReferenceFile[] =
    "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/command/"
    "reference.textproto";
inline constexpr char kShippedAtlasUrdfFile[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf";
// LINT.ThenChange(//legged_nmpc/legged_common_mpc/BUILD.bazel:shipped_atlas_data)

/** The absolute paths of the shipped DRC Atlas's files in the runfiles. */
struct ShippedAtlasFiles {
  std::string taskFile;
  std::string referenceFile;
  std::string urdfFile;
};

/** Returns the shipped DRC Atlas's files, or NotFound when one is not in the
 * runfiles. */
inline absl::StatusOr<ShippedAtlasFiles> resolveShippedAtlasFiles() {
  absl::StatusOr<std::string> taskFile =
      robot::resolveResourcePath(kShippedAtlasTaskFile);
  if (!taskFile.ok()) return taskFile.status();
  absl::StatusOr<std::string> referenceFile =
      robot::resolveResourcePath(kShippedAtlasReferenceFile);
  if (!referenceFile.ok()) return referenceFile.status();
  absl::StatusOr<std::string> urdfFile =
      robot::resolveResourcePath(kShippedAtlasUrdfFile);
  if (!urdfFile.ok()) return urdfFile.status();
  return ShippedAtlasFiles{.taskFile = *std::move(taskFile),
                           .referenceFile = *std::move(referenceFile),
                           .urdfFile = *std::move(urdfFile)};
}

/** The settings and Pinocchio model of a task file on the shipped DRC Atlas's
 * URDF. */
struct ShippedAtlasModel {
  std::unique_ptr<ModelSettings> settings;
  std::unique_ptr<PinocchioInterface> pinocchioInterface;
};

/** Returns the model settings of `task` on the URDF `urdfFile`, `mpcName`
 * keying the CppAD model folder, and the Pinocchio model they select; the
 * error of the first that is refused. */
inline absl::StatusOr<ShippedAtlasModel> loadShippedAtlasModel(
    const mpc_config::TaskFile& task,
    absl::string_view urdfFile,
    absl::string_view mpcName) {
  absl::StatusOr<ModelSettings> settings =
      ModelSettings::Create(task, urdfFile, mpcName, /*verbose=*/false);
  if (!settings.ok()) return settings.status();
  ShippedAtlasModel model;
  model.settings = std::make_unique<ModelSettings>(*std::move(settings));
  absl::StatusOr<PinocchioInterface> pinocchioInterface =
      loadCustomPinocchioInterface(task, urdfFile, *model.settings);
  if (!pinocchioInterface.ok()) return pinocchioInterface.status();
  model.pinocchioInterface =
      std::make_unique<PinocchioInterface>(*std::move(pinocchioInterface));
  return model;
}

}  // namespace ocs2::legged
