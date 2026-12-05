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

#include <algorithm>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gtest/gtest.h"

#include "robot_core/ResourcePaths.h"

// The data files of a test in its Bazel runfiles: the shipped robots' task
// files and descriptions.

namespace ocs2::legged {

/**
 * Returns the absolute path of the repository-relative `relativePath` in the
 * test's runfiles (robot::resolveResourcePath()), or an empty string after a
 * failed expectation that says why: the file is not in the test's `data`.
 */
inline std::string runfilePath(absl::string_view relativePath) {
  absl::StatusOr<std::string> path = robot::resolveResourcePath(relativePath);
  if (!path.ok()) {
    ADD_FAILURE() << path.status();
    return std::string();
  }
  return *std::move(path);
}

/**
 * Returns every `robot_models/<robot>/<package>/config/mpc/task.textproto` in
 * the runfiles whose package name ends in `packageSuffix` (every package for an
 * empty one), as a path relative to the repository root, sorted. Found by
 * walking the directories rather than by looking up known names, so that a
 * package the test's `data` pulls in but its lists do not name is still seen.
 * Empty, after a failed expectation, when the runfiles have no `robot_models`.
 */
inline std::vector<std::string> taskFilesInRunfiles(
    absl::string_view packageSuffix) {
  std::vector<std::string> found;
  const std::string robotModels = runfilePath("robot_models");
  if (robotModels.empty()) return found;
  std::error_code error;
  const std::filesystem::directory_iterator robots(robotModels, error);
  if (error) {
    ADD_FAILURE() << "listing " << robotModels << ": " << error.message();
    return found;
  }
  for (const std::filesystem::directory_entry& robot : robots) {
    if (!robot.is_directory(error)) continue;
    const std::filesystem::directory_iterator packages(robot.path(), error);
    if (error) {
      ADD_FAILURE() << "listing " << robot.path() << ": " << error.message();
      continue;
    }
    const std::string robotName = robot.path().filename().string();
    for (const std::filesystem::directory_entry& package : packages) {
      const std::string packageName = package.path().filename().string();
      if (!package.is_directory(error) ||
          !absl::EndsWith(packageName, packageSuffix)) {
        continue;
      }
      // Built by hand rather than with std::filesystem::relative, which
      // resolves the runfiles' symlinks into the source tree and would then no
      // longer be relative to the repository root.
      const std::string relativePath =
          absl::StrCat("robot_models/", robotName, "/", packageName,
                       "/config/mpc/task.textproto");
      if (std::filesystem::exists(
              package.path() / "config" / "mpc" / "task.textproto", error)) {
        found.push_back(relativePath);
      }
    }
  }
  std::sort(found.begin(), found.end());
  return found;
}

}  // namespace ocs2::legged
