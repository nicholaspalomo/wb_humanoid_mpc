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

#include <chrono>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <system_error>

#include "absl/strings/string_view.h"
#include "gtest/gtest.h"

// The files a test writes and reads in its temporary directory.

namespace ocs2::legged {

/**
 * Returns the path of `name` in the test's temporary directory:
 * ::testing::TempDir(), which is TEST_TMPDIR under Bazel and the system's
 * temporary directory otherwise.
 */
inline std::string testTmpPath(absl::string_view name) {
  return (std::filesystem::path(::testing::TempDir()) / std::string(name))
      .string();
}

/**
 * Returns testTmpPath(`name`) as an empty directory: what a previous run left
 * there is removed.
 */
inline std::string scratchDirectory(absl::string_view name) {
  const std::filesystem::path directory = testTmpPath(name);
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  std::filesystem::create_directories(directory, error);
  return directory.string();
}

/** Writes `contents` at `path`, replacing the file, after creating its parent
 * directories. */
inline void writeTestFile(absl::string_view path, absl::string_view contents) {
  const std::filesystem::path file(path);
  std::error_code error;
  std::filesystem::create_directories(file.parent_path(), error);
  std::ofstream(file, std::ios::trunc) << contents;
}

/** Writes `contents` to testTmpPath(`name`), replacing the file; returns its
 * path. */
inline std::string writeTestTmpFile(absl::string_view name,
                                    absl::string_view contents) {
  const std::string path = testTmpPath(name);
  writeTestFile(path, contents);
  return path;
}

/** Returns the contents of the file at `path`; empty when it cannot be read. */
inline std::string readTestFile(absl::string_view path) {
  std::ifstream file{std::filesystem::path(path)};
  return std::string(std::istreambuf_iterator<char>(file),
                     std::istreambuf_iterator<char>());
}

/**
 * Moves the modification time of the file at `path` by `offset` from its
 * current one, so that a rewrite within the file system's clock tick still
 * shows as a change. A test failure when the file has no time to move.
 */
inline void shiftWriteTime(absl::string_view path,
                           std::chrono::seconds offset) {
  const std::filesystem::path file(path);
  std::error_code error;
  const std::filesystem::file_time_type writeTime =
      std::filesystem::last_write_time(file, error);
  if (!error) std::filesystem::last_write_time(file, writeTime + offset, error);
  if (error) ADD_FAILURE() << path << ": " << error.message();
}

}  // namespace ocs2::legged
