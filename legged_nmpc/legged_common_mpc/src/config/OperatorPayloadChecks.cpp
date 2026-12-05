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

#include "legged_common_mpc/config/OperatorPayloadChecks.h"

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/message.h"

#include "legged_common_mpc/common/StatusMacros.h"
#include "legged_mpc_config/joint_pd_gains_file.pb.h"
#include "legged_mpc_config/joint_pd_gains_update.pb.h"
#include "legged_mpc_config/mpc_parameter_update.nproto.h"
#include "legged_mpc_config/mpc_parameter_update.nproto.pb.h"
#include "legged_mpc_config/mpc_parameter_update.pb.h"
#include "nproto/Schema.h"

namespace ocs2::legged {

absl::Status checkPayloadSchema(const google::protobuf::Message& message) {
  const std::vector<std::string> unknown = nproto::UnknownFieldPaths(message);
  if (unknown.empty()) return absl::OkStatus();
  return absl::FailedPreconditionError(
      absl::StrCat("the ", message.GetDescriptor()->full_name(),
                   " has fields this build's schema does not (",
                   absl::StrJoin(unknown, ", "),
                   "): it was sent by a build with another schema version"));
}

std::string mpcParameterUpdateSchemaFingerprint() {
  return nproto::SchemaFingerprint(
      *legged_mpc_config::MpcParameterUpdate::descriptor());
}

absl::Status checkMpcParameterUpdate(
    const legged_mpc_config::MpcParameterUpdate& message,
    absl::string_view robotName,
    absl::string_view taskFileIdentity) {
  if (absl::Status schema = checkPayloadSchema(message); !schema.ok()) {
    return schema;
  }
  if (const std::string own = mpcParameterUpdateSchemaFingerprint();
      message.schema_fingerprint() != own) {
    return absl::FailedPreconditionError(
        absl::StrCat("the MpcParameterUpdate has the schema fingerprint '",
                     message.schema_fingerprint(), "', this build's is '", own,
                     "': it was sent by a build with another schema version"));
  }
  if (!robotName.empty() &&
      message.task().model_settings().robot_name() != robotName) {
    return absl::FailedPreconditionError(
        absl::StrCat("the MpcParameterUpdate is the task file of the robot '",
                     message.task().model_settings().robot_name(),
                     "', and this is '", robotName, "'"));
  }
  if (!taskFileIdentity.empty() && message.config_path() != taskFileIdentity) {
    return absl::FailedPreconditionError(
        absl::StrCat("the MpcParameterUpdate is the task file ",
                     message.config_path().empty() ? "<no config_path>"
                                                   : message.config_path(),
                     ", and this one runs ", taskFileIdentity,
                     ": an update of another configuration is not applied"));
  }
  return absl::OkStatus();
}

absl::StatusOr<mpc_config::MpcParameterUpdate> acceptMpcParameterUpdate(
    const legged_mpc_config::MpcParameterUpdate& message,
    absl::string_view robotName,
    absl::string_view taskFileIdentity) {
  RETURN_IF_ERROR(
      checkMpcParameterUpdate(message, robotName, taskFileIdentity));
  mpc_config::MpcParameterUpdate update;
  if (const absl::Status converted = mpc_config::FromProto(message, &update);
      !converted.ok()) {
    return absl::Status(converted.code(), absl::StrCat("it does not convert: ",
                                                       converted.message()));
  }
  return update;
}

std::string jointPdGainsFileSchemaFingerprint() {
  return nproto::SchemaFingerprint(
      *legged_mpc_config::JointPdGainsFile::descriptor());
}

absl::Status checkJointPdGainsUpdate(
    const legged_mpc_config::JointPdGainsUpdate& message,
    absl::string_view pdGainsFileIdentity) {
  if (absl::Status schema = checkPayloadSchema(message); !schema.ok()) {
    return schema;
  }
  if (const std::string own = jointPdGainsFileSchemaFingerprint();
      message.schema_fingerprint() != own) {
    return absl::FailedPreconditionError(
        absl::StrCat("the JointPdGainsUpdate has the schema fingerprint '",
                     message.schema_fingerprint(), "', this build's is '", own,
                     "': it was sent by a build with another schema version"));
  }
  if (!pdGainsFileIdentity.empty() &&
      message.config_path() != pdGainsFileIdentity) {
    return absl::FailedPreconditionError(
        absl::StrCat("the JointPdGainsUpdate is the joint PD gains file ",
                     message.config_path().empty() ? "<no config_path>"
                                                   : message.config_path(),
                     ", and this one runs ", pdGainsFileIdentity,
                     ": an update of another configuration is not applied"));
  }
  return absl::OkStatus();
}

}  // namespace ocs2::legged
