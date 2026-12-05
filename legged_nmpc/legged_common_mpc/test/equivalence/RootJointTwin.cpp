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

#include "pinocchio/fwd.hpp"

#include "legged_nmpc/legged_common_mpc/test/equivalence/RootJointTwin.h"

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "pinocchio/multibody/fwd.hpp"
#include "pinocchio/multibody/joint/fwd.hpp"
#include "pinocchio/multibody/joint/joint-composite.hpp"  // IWYU pragma: keep
#include "pinocchio/multibody/joint/joint-spherical-ZYX.hpp"  // IWYU pragma: keep
#include "pinocchio/multibody/joint/joint-translation.hpp"  // IWYU pragma: keep
#include "pinocchio/multibody/model.hpp"                    // IWYU pragma: keep

namespace ocs2::legged {

pinocchio::JointModelComposite eulerRootJoint() {
  pinocchio::JointModelComposite root(2);
  root.addJoint(pinocchio::JointModelTranslation());
  // NOLINTNEXTLINE(spherical-zyx): the Euler root of the oracle the quaternion root is compared with
  root.addJoint(pinocchio::JointModelSphericalZYX());
  return root;
}

absl::StatusOr<pinocchio::Model> withRootJoint(
    const pinocchio::Model& model, const pinocchio::JointModel& root) {
  if (model.njoints < 2 || model.parents[1] != 0) {
    return absl::InvalidArgumentError(
        "[withRootJoint] the model has no root joint under the universe");
  }
  pinocchio::Model twin;
  twin.name = model.name;
  twin.gravity = model.gravity;
  for (pinocchio::JointIndex joint = 1;
       joint < static_cast<pinocchio::JointIndex>(model.njoints); ++joint) {
    const pinocchio::JointIndex added =
        joint == 1
            ? twin.addJoint(/*parent=*/0, root, model.jointPlacements[joint],
                            model.names[joint])
            : twin.addJoint(model.parents[joint], model.joints[joint],
                            model.jointPlacements[joint], model.names[joint]);
    if (added != joint) {
      return absl::InternalError(
          absl::StrCat("[withRootJoint] the twin numbers joint ",
                       model.names[joint], " ", added, " rather than ", joint));
    }
    twin.inertias[joint] = model.inertias[joint];
  }
  // Frame 0 is the universe of both; every other frame keeps its index, so its
  // parent frame's index is the model's.
  for (pinocchio::FrameIndex frame = 1;
       frame < static_cast<pinocchio::FrameIndex>(model.nframes); ++frame) {
    // The joints' inertias already include every body's: the frames add none.
    twin.addFrame(model.frames[frame], /*append_inertia=*/false);
  }
  return twin;
}

}  // namespace ocs2::legged
