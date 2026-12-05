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

#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/ModelSettings.h"

namespace ocs2::legged {

/**
 * The gains of a stance foot's pose-tangent rows [p; e] (kPoseTangentDim of
 * them: the position, then the orientation error), shared by the centroidal
 * MPC's stance twist constraint and the whole-body MPC's stance acceleration
 * constraint. Passive data.
 */
struct StanceFootGainMatrices {
  // The pose gains: position_error_gain_z on the z row and
  // orientation_error_gain on the orientation rows, each only when it is not
  // zero; zero elsewhere. kPoseTangentDim x kPoseTangentDim.
  matrix_t Ax;
  // The twist gains: linear_velocity_error_gain_xy on the x and y rows,
  // linear_velocity_error_gain_z on the z row and angular_velocity_error_gain
  // on the orientation rows; diagonal, kPoseTangentDim x kPoseTangentDim.
  matrix_t Av;
};

/** Returns the stance foot gains of the foot constraint `gains`. */
StanceFootGainMatrices stanceFootGainMatrices(
    const ModelSettings::FootConstraintConfig& gains);

}  // namespace ocs2::legged
