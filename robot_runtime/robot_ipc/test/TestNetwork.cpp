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

#include "robot_runtime/robot_ipc/test/TestNetwork.h"

#include <unistd.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"

#include "robot_ipc/Bus.h"
#include "robot_ipc/BusOptions.h"
#include "robot_ipc/NetworkConfig.h"
#include "robot_ipc/NodeEndpoint.h"

namespace robot::ipc {
namespace {

// The test domains: away from domain 0 of the shipped network file, and within
// the ports of NetworkConfig.
// LINT.IfChange(test_domains)
constexpr int kFirstTestDomain = 100;
constexpr int kTestDomains = 100;
// LINT.ThenChange(//robot_runtime/robot_ipc/python/robot_ipc/isolated_network.py:test_domains)

struct ProcessDomain {
  int domainId = 0;
  std::string tag;
};

const ProcessDomain& processDomain() {
  static const absl::NoDestructor<ProcessDomain> kDomain([] {
    std::random_device entropy;
    const uint64_t draw = (static_cast<uint64_t>(entropy()) << 32) | entropy();
    const int64_t pid = ::getpid();
    return ProcessDomain{
        .domainId = kFirstTestDomain + static_cast<int>(draw % kTestDomains),
        // LINT.IfChange(test_domain_tag)
        .tag = absl::StrCat("robot_ipc_test_", pid, "_", absl::Hex(draw))};
    // LINT.ThenChange(//robot_runtime/robot_ipc/python/robot_ipc/isolated_network.py:test_domain_tag)
  }());
  return *kDomain;
}

}  // namespace

NetworkConfig isolatedTestNetwork(absl::Span<const std::string> nodeNames,
                                  int domainIndex) {
  NetworkConfig network;
  for (const std::string& name : nodeNames) {
    network.nodes.push_back(
        NodeEndpoint{.name = name, .host = std::string(kLoopbackHost)});
  }
  network.domainId = kFirstTestDomain + (processDomain().domainId -
                                         kFirstTestDomain + domainIndex) %
                                            kTestDomains;
  network.domainTag = domainIndex == 0
                          ? processDomain().tag
                          : absl::StrCat(processDomain().tag, "_", domainIndex);
  return network;
}

std::unique_ptr<Bus> createIsolatedTestBus(absl::string_view nodeName,
                                           int domainIndex,
                                           absl::Duration ioPollPeriod) {
  BusOptions options;
  options.nodeName = std::string(nodeName);
  options.network = isolatedTestNetwork({options.nodeName}, domainIndex);
  options.ioPollPeriod = ioPollPeriod;
  absl::StatusOr<std::unique_ptr<Bus>> bus = Bus::Create(std::move(options));
  CHECK_OK(bus.status());
  return *std::move(bus);
}

}  // namespace robot::ipc
