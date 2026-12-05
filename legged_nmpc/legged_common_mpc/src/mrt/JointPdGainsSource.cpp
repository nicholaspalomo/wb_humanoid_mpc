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

#include "legged_common_mpc/mrt/JointPdGainsSource.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_common_mpc/config/robot/JointPdGainsFromConfig.h"
#include "legged_common_mpc/mrt/JointPdGains.h"
#include "legged_mpc_config/joint_pd_gains_file.nproto.h"

namespace ocs2::legged {

namespace {

/** Logs that `gains` were loaded from `source`, with the default and the MPC
 * joints' kp and kd (`mpcJointNames`, in the gains' order). */
void logLoadedGains(const char* absl_nonnull controllerName,
                    absl::string_view source,
                    const JointPdGains& gains,
                    absl::Span<const std::string> mpcJointNames) {
  LOG(INFO) << "[" << controllerName << "] Loaded joint PD gains from "
            << source;
  LOG(INFO) << "[PD_GAINS_DEBUG] default_kp=" << gains.defaults.kp
            << " default_kd=" << gains.defaults.kd;
  for (size_t i = 0; i < mpcJointNames.size(); ++i) {
    LOG(INFO) << "  mpc_joint[" << i << "] " << mpcJointNames[i]
              << " kp=" << gains.mpcJointKp[i] << " kd=" << gains.mpcJointKd[i];
  }
}

}  // namespace

absl::StatusOr<JointPdGainsSource::Initial> JointPdGainsSource::loadInitial(
    const char* absl_nonnull controllerName,
    absl::string_view pdGainsFile,
    const ModelSettings& modelSettings) {
  Initial initial;
  // The write time first, then the gains: a save that lands between the two is
  // reloaded by the next poll.
  initial.writeTime = jointPdGainsFileWriteTime(pdGainsFile);
  // At start-up there are no gains in use to keep, and the controller has none
  // of its own: no file, a missing one or one it refuses, and it does not
  // start.
  ASSIGN_OR_RETURN(
      initial.gains,
      loadRequiredJointPdGains(pdGainsFile, modelSettings.mpcModelJointNames,
                               modelSettings.fixedJointNames, controllerName));
  logLoadedGains(controllerName, pdGainsFile, initial.gains,
                 modelSettings.mpcModelJointNames);
  return initial;
}

JointPdGainsSource::JointPdGainsSource(const char* absl_nonnull controllerName,
                                       std::string pdGainsFile,
                                       const ModelSettings& modelSettings,
                                       Initial initial)
    : controllerName_(controllerName),
      pdGainsFile_(std::move(pdGainsFile)),
      mpcJointNames_(modelSettings.mpcModelJointNames),
      fixedJointNames_(modelSettings.fixedJointNames),
      lastWriteTime_(initial.writeTime),
      gains_(std::move(initial.gains)),
      mailbox_(gains_) {}

absl::Status JointPdGainsSource::post(const absl::StatusOr<JointPdGains>& gains,
                                      absl::string_view source,
                                      uint64_t ticket) {
  if (!gains.ok()) {
    LOG(WARNING) << "[" << controllerName_ << "] Refused the PD gains from "
                 << source
                 << "; the gains in use are kept: " << gains.status().message();
    return gains.status();
  }
  logLoadedGains(controllerName_, source, *gains, mpcJointNames_);
  return mailbox_.post(*gains, ticket);
}

absl::Status JointPdGainsSource::set(
    const mpc_config::JointPdGainsFile& gains) {
  uint64_t ticket = 0;
  {
    // Its place in line and its arrival before anything else: gains handed in
    // after these win, however fast they are resolved, and a gains file written
    // before them does not undo them (pollFile()).
    absl::MutexLock lock(&fileMutex_);
    ticket = mailbox_.takeTicket();
    liveGainsArrival_ = std::filesystem::file_time_type::clock::now();
  }
  LOG(INFO) << "[" << controllerName_ << "] setPdGains received gains for "
            << gains.joint_gains.size() << " named joints";
  RETURN_IF_ERROR(
      post(jointPdGainsFromConfig(gains, mpcJointNames_, fixedJointNames_),
           "setPdGains", ticket));
  LOG(INFO) << "[" << controllerName_
            << "] PD gains from setPdGains are applied at the next control "
               "cycle.";
  return absl::OkStatus();
}

void JointPdGainsSource::pollFile() {
  if (pdGainsFile_.empty()) return;
  absl::MutexLock lock(&fileMutex_);
  std::error_code ec;
  const std::filesystem::file_time_type lastWrite =
      std::filesystem::last_write_time(pdGainsFile_, ec);
  if (ec || lastWrite == lastWriteTime_) return;
  LOG(INFO) << "[" << controllerName_ << "] PD gains file changed (old="
            << lastWriteTime_.time_since_epoch().count()
            << " new=" << lastWrite.time_since_epoch().count()
            << "). Reloading...";
  lastWriteTime_ = lastWrite;
  if (liveGainsArrival_.has_value() && lastWrite < *liveGainsArrival_) {
    LOG(INFO) << "[" << controllerName_ << "] " << pdGainsFile_
              << " was written before the newest gains of setPdGains(), which "
                 "supersede it; it was not applied.";
    return;
  }
  const uint64_t ticket = mailbox_.takeTicket();
  absl::StatusOr<std::optional<JointPdGains>> loaded =
      loadJointPdGains(pdGainsFile_, mpcJointNames_, fixedJointNames_);
  // A refused file is logged by post() and leaves the gains in use.
  if (!loaded.ok()) {
    post(loaded.status(), pdGainsFile_, ticket)
        .IgnoreError();  // logged by post(); the gains in use are kept
    return;
  }
  if (!loaded->has_value()) {
    return;  // gone again (an editor that saves by renaming); the next poll
             // sees the new file
  }
  post(**std::move(loaded), pdGainsFile_, ticket)
      .IgnoreError();  // logged by post(); the gains in use are kept
}

}  // namespace ocs2::legged
