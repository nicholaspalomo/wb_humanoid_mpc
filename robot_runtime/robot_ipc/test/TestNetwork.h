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

#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"

#include "robot_ipc/Bus.h"
#include "robot_ipc/BusOptions.h"
#include "robot_ipc/NetworkConfig.h"

namespace robot::ipc {

/**
 * A network of `nodeNames` on 127.0.0.1 that no other process joins: its domain
 * id and domain tag are drawn once per process, so the tests that Bazel runs at
 * once never discover each other, while every bus of this process (any call
 * with the same `domainIndex`) shares the domain. A test that needs two
 * networks apart (the two ends of a relay) uses two indices. Pass it to a child
 * process with formatNetworkConfig() to share it across processes.
 */
NetworkConfig isolatedTestNetwork(absl::Span<const std::string> nodeNames,
                                  int domainIndex = 0);

/** An IO poll period short enough for the tests whose buses exchange many
 * messages in quick succession. */
inline constexpr absl::Duration kShortTestIoPollPeriod = absl::Milliseconds(5);

/**
 * A bus that publishes as `nodeName` on isolatedTestNetwork({nodeName},
 * domainIndex) and polls its IO every `ioPollPeriod`. CHECK-fails when it
 * cannot be created.
 */
std::unique_ptr<Bus> createIsolatedTestBus(
    absl::string_view nodeName,
    int domainIndex = 0,
    absl::Duration ioPollPeriod = BusOptions::kDefaultIoPollPeriod);

}  // namespace robot::ipc
