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

#include "legged_nmpc/legged_common_mpc_app/node/test/ScriptedRobot.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "google/protobuf/message.h"
#include "ocs2_mpc/SystemObservation.h"

#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_mpc_ipc/MpcMessageConversions.h"
#include "legged_mpc_ipc/Topics.h"
#include "legged_mpc_msgs/mpc_observation.pb.h"
#include "legged_mpc_msgs/mpc_policy.pb.h"
#include "robot_ipc/Bus.h"
#include "robot_ipc/Delivery.h"
#include "robot_runtime/robot_core/test/TestSupport.h"
#include "robot_runtime/robot_ipc/test/TestNetwork.h"

namespace ocs2::legged::node::test_support {
namespace {

namespace topics = ::ocs2::legged::ipc::topics;

}  // namespace

ScriptedRobot::ScriptedRobot()
    : robot_(robot::ipc::createIsolatedTestBus("robot")),
      operator_(robot::ipc::createIsolatedTestBus("operator")) {}

ScriptedRobot::~ScriptedRobot() {
  robot_->stop();
  operator_->stop();
}

absl::Status ScriptedRobot::start() {
  RETURN_IF_ERROR(robot_->subscribe<legged_mpc_msgs::MpcPolicy>(
      topics::kMpcPolicy, robot::ipc::Delivery::kAll,
      [this](const legged_mpc_msgs::MpcPolicy& policy) {
        absl::MutexLock lock(mutex_);
        policies_.push_back(policy);
      }));
  RETURN_IF_ERROR(robot_->start());
  return operator_->start();
}

legged_mpc_msgs::MpcObservation ScriptedRobot::observationMessage(
    const SystemObservation& observation,
    uint64_t sequence,
    uint64_t requested,
    uint64_t fullRequested) {
  legged_mpc_msgs::MpcObservation message;
  ipc::toProto(observation, message.mutable_observation());
  message.mutable_resets()->set_requested(requested);
  message.mutable_resets()->set_full_requested(fullRequested);
  message.set_sequence(sequence);
  return message;
}

std::optional<legged_mpc_msgs::MpcPolicy> ScriptedRobot::solve(
    const legged_mpc_msgs::MpcObservation& observation, double timeoutSeconds) {
  const double time = observation.observation().time();
  absl::Time nextSend = absl::InfinitePast();
  const bool arrived = robot::waitUntil(
      [&]() {
        // Resent every 10 ms: the server skips a repeated sequence number, so a
        // resend is never solved twice.
        if (absl::Now() >= nextSend) {
          robot_->publish(topics::kRobotMpcObservation, observation)
              .IgnoreError();
          nextSend = absl::Now() + absl::Milliseconds(10);
        }
        return policySolvedAt(time).has_value();
      },
      absl::Seconds(timeoutSeconds));
  if (!arrived) return std::nullopt;
  return policySolvedAt(time);
}

bool ScriptedRobot::sendAsOperator(absl::string_view topic,
                                   const google::protobuf::Message& message,
                                   absl::FunctionRef<bool()> received) {
  absl::Time nextSend = absl::InfinitePast();
  return robot::waitUntil(
      [&]() {
        if (absl::Now() >= nextSend) {
          operator_->publish(topic, message).IgnoreError();
          nextSend = absl::Now() + absl::Milliseconds(10);
        }
        return received();
      },
      absl::Seconds(30));
}

std::optional<legged_mpc_msgs::MpcPolicy> ScriptedRobot::policySolvedAt(
    double time) const {
  absl::MutexLock lock(mutex_);
  for (size_t index = policies_.size(); index-- > 0;) {
    if (policies_[index].init_observation().time() == time) {
      return policies_[index];
    }
  }
  return std::nullopt;
}

size_t ScriptedRobot::numPolicies() const {
  absl::MutexLock lock(mutex_);
  return policies_.size();
}

}  // namespace ocs2::legged::node::test_support
