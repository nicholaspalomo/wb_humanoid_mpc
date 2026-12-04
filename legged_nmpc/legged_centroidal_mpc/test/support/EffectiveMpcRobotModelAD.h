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

#include "absl/status/statusor.h"
#include "ocs2_core/automatic_differentiation/Types.h"

#include "legged_centroidal_mpc/CentroidalMpcInterface.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"

namespace ocs2::legged::test {

/**
 * Builds a CppAD robot model equal to the one `interface`'s optimal control
 * problem is taped on: the wrench-space centroidal model, or under
 * contact_input_parameterization: "basis_vectors" its basis-vector decorator
 * with the bases of the task file's contacts block. For tests that build a
 * taped term by hand beside the interface's own. The model keeps no reference
 * to `interface`.
 *
 * @return the errors of contactWrenchConeBasesFromConfig() and
 * BasisInputsModelDecorator::Create().
 */
absl::StatusOr<std::unique_ptr<MpcRobotModelBase<ad_scalar_t>>>
effectiveMpcRobotModelADOf(CentroidalMpcInterface& interface);

}  // namespace ocs2::legged::test
