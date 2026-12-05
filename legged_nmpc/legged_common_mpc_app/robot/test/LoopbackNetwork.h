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

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"

#include "robot_ipc/Bus.h"
#include "robot_ipc/NetworkConfig.h"

namespace ocs2::legged::test_support {

/**
 * Writes a network file at `path` that puts each of `nodes` on 127.0.0.1 in
 * this test process's own domain (robot::ipc::isolatedTestNetwork()), with
 * the shipped topics' QoS, and loads it back, as the child processes of a test
 * read it (--network_config).
 */
absl::StatusOr<robot::ipc::NetworkConfig> writeLoopbackNetworkFile(
    absl::string_view path, absl::Span<const std::string> nodes);

/** The IO poll period of the buses createBus() makes, and the poll period of
 * the tests' robot::waitUntil() calls on them. */
inline constexpr absl::Duration kLoopbackPollPeriod = absl::Milliseconds(5);

/** A bus of `network` that publishes as `node`, polling its IO every
 * kLoopbackPollPeriod. CHECK-fails when it cannot be created. */
std::unique_ptr<robot::ipc::Bus> createBus(
    const robot::ipc::NetworkConfig& network, absl::string_view node);

}  // namespace ocs2::legged::test_support
