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

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_common_mpc/mrt/JointPdGainsMailbox.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"

namespace ocs2::legged {

/**
 * The joint PD gains an MRT joint controller commands, and where new ones come
 * from: the robot's gains file, reloaded when it is written (pollFile()), and
 * complete gains files handed in live, as the tuning GUI publishes them on
 * operator/pd_gains (set()). Both are resolved on the caller's thread and
 * reach the control thread through a JointPdGainsMailbox, which receive()
 * takes from without locking or allocating.
 *
 * Built from the gains loadInitial() read. set() and pollFile() are
 * thread-safe, for non-realtime threads; receive() and gains() are for the
 * control thread alone.
 */
class JointPdGainsSource {
 public:
  /** The gains a controller starts on, and the write time of their file when
   * they were read. */
  struct Initial {
    std::filesystem::file_time_type writeTime;
    JointPdGains gains;
  };

  /**
   * Reads the gains of `pdGainsFile` (loadRequiredJointPdGains()) for the
   * joints of `modelSettings`, with the file's write time, read first so that
   * a save landing in between is reloaded by the next poll. Logs the gains,
   * prefixed with `controllerName`.
   *
   * @return The errors of loadRequiredJointPdGains(): InvalidArgument when
   * `pdGainsFile` is empty, cannot be read or is refused, NotFound when it does
   * not exist (a controller does not start on gains nobody wrote for the
   * robot).
   */
  static absl::StatusOr<Initial> loadInitial(
      const char* absl_nonnull controllerName,
      absl::string_view pdGainsFile,
      const ModelSettings& modelSettings);

  /**
   * The gains `initial` of `pdGainsFile`, for the MPC and fixed joints of
   * `modelSettings` (copied). `controllerName` prefixes the log lines and must
   * outlive the source (a string literal).
   */
  JointPdGainsSource(const char* absl_nonnull controllerName,
                     std::string pdGainsFile,
                     const ModelSettings& modelSettings,
                     Initial initial);

  // The mailbox holds a mutex: neither copied nor moved.
  JointPdGainsSource(const JointPdGainsSource&) = delete;
  JointPdGainsSource& operator=(const JointPdGainsSource&) = delete;
  ~JointPdGainsSource() = default;

  /**
   * Resolves the gains of a complete gains file (jointPdGainsFromConfig())
   * without writing the file and posts them to the control thread. Gains
   * jointPdGainsFromConfig() refuses are returned as its InvalidArgument and
   * change nothing. Of files passed in concurrently (here, or by pollFile()),
   * the last one passed in wins, whichever is resolved first. Thread-safe.
   */
  absl::Status set(const mpc_config::JointPdGainsFile& gains);

  /**
   * Reloads the gains file when it has been written since it was last read,
   * for a non-realtime thread to call at the rate the file should be checked.
   * A file that does not parse is logged and leaves the gains as they are. A
   * file written before the gains set() was last handed (a Save followed by
   * more tuning within one poll period) is an older edit and is not applied
   * over them. Thread-safe.
   */
  void pollFile();

  /** Takes the newest gains posted since the last call into use, as a copy
   * between preallocated vectors. Control thread. */
  void receive() { mailbox_.receive(gains_); }

  /** The gains in use. Control thread. */
  const JointPdGains& gains() const { return gains_; }

 private:
  /**
   * Posts `gains` (resolved from `source`, for the log) to the control thread
   * with `ticket`, taken from the mailbox when they were handed in; an error is
   * logged and returned, and posts nothing. Caller's thread.
   */
  absl::Status post(const absl::StatusOr<JointPdGains>& gains,
                    absl::string_view source,
                    uint64_t ticket);

  const char* absl_nonnull controllerName_;
  /** The gains file read and watched; empty: none. */
  const std::string pdGainsFile_;
  // The joints of the model settings the gains are resolved for: copies, read
  // by the threads that load gains.
  const std::vector<std::string> mpcJointNames_;
  const std::vector<std::string> fixedJointNames_;
  // The file watcher (pollFile()), from the write time loadInitial() recorded
  // before it read the initial gains.
  absl::Mutex fileMutex_;
  std::filesystem::file_time_type lastWriteTime_ ABSL_GUARDED_BY(fileMutex_);
  // When set() was last handed gains, on the clock of the file's modification
  // times: a gains file written before it is an older edit than those gains,
  // and pollFile() does not apply it. nullopt: never.
  std::optional<std::filesystem::file_time_type> liveGainsArrival_
      ABSL_GUARDED_BY(fileMutex_);
  // The gains the control thread commands, and the mailbox the other threads
  // post new ones to.
  JointPdGains gains_;
  JointPdGainsMailbox mailbox_;
};

}  // namespace ocs2::legged
