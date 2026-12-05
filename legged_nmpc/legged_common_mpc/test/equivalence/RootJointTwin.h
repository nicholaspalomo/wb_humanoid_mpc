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

// Pinocchio forward declarations must be included first.
#include "pinocchio/fwd.hpp"

#include "absl/status/statusor.h"
#include "pinocchio/multibody/fwd.hpp"
#include "pinocchio/multibody/joint/fwd.hpp"
#include "pinocchio/multibody/joint/joint-composite.hpp"  // IWYU pragma: keep
#include "pinocchio/multibody/model.hpp"                  // IWYU pragma: keep

namespace ocs2::legged {

/** Returns the Euler root joint of the oracles, Composite(Translation,
 * SphericalZYX), that the quaternion root is compared with. */
pinocchio::JointModelComposite eulerRootJoint();

/**
 * Returns `model` with its root joint (joint 1, a child of the universe)
 * replaced by `root`: every other joint, its placement, name and inertia, the
 * gravity and every frame kept, each under its index. The joint limits and the
 * armature are the new joints' defaults; a caller that needs them copies them.
 * InvalidArgument when `model` has no root joint, Internal when the copy
 * numbers a joint differently.
 */
absl::StatusOr<pinocchio::Model> withRootJoint(
    const pinocchio::Model& model, const pinocchio::JointModel& root);

}  // namespace ocs2::legged
