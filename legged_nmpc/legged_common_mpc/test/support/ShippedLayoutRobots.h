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

#include <array>
#include <memory>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gtest/gtest.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/config/weights/StateInputLayout.h"
#include "robot_core/ResourcePaths.h"

namespace ocs2::legged {

/** A shipped robot configuration, from the repository root. */
struct ShippedRobot {
  const char* absl_nonnull name;
  const char* absl_nonnull taskFile;
  const char* absl_nonnull urdfFile;
  StateInputLayout::Mpc mpc;
};

/** One shipped robot per quaternion layout: the centroidal DRC Atlas and the
 * whole-body G1. The target :shipped_layout_robots brings their files into the
 * runfiles. */
// LINT.IfChange(shipped_layout_robots)
inline constexpr std::array<ShippedRobot, 2> kShippedLayoutRobots = {{
    {.name = "drc_atlas_centroidal_mpc",
     .taskFile = "robot_models/drc_atlas/drc_atlas_centroidal_mpc/config/mpc/"
                 "task.textproto",
     .urdfFile = "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf",
     .mpc = StateInputLayout::Mpc::kCentroidal},
    {.name = "g1_wb_mpc",
     .taskFile = "robot_models/unitree_g1/g1_wb_mpc/config/mpc/task.textproto",
     .urdfFile = "robot_models/unitree_g1/g1_description/urdf/g1_29dof.urdf",
     .mpc = StateInputLayout::Mpc::kWholeBody},
}};
// LINT.ThenChange(//legged_nmpc/legged_common_mpc/BUILD.bazel:shipped_layout_robots_data)

/** Returns the model settings of `robot`'s shipped files, `mpcName` keying the
 * CppAD model folder; null after a failed expectation when they cannot be
 * resolved or are refused. */
inline std::unique_ptr<ModelSettings> shippedModelSettings(
    const ShippedRobot& robot, absl::string_view mpcName) {
  const absl::StatusOr<std::string> taskFile =
      robot::resolveResourcePath(robot.taskFile);
  const absl::StatusOr<std::string> urdfFile =
      robot::resolveResourcePath(robot.urdfFile);
  EXPECT_TRUE(taskFile.ok()) << taskFile.status();
  EXPECT_TRUE(urdfFile.ok()) << urdfFile.status();
  if (!taskFile.ok() || !urdfFile.ok()) return nullptr;
  absl::StatusOr<ModelSettings> settings =
      ModelSettings::Create(*taskFile, *urdfFile, mpcName);
  EXPECT_TRUE(settings.ok()) << settings.status();
  return settings.ok() ? std::make_unique<ModelSettings>(*std::move(settings))
                       : nullptr;
}

}  // namespace ocs2::legged
