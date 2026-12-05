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

#include "legged_common_mpc/common/StanceFootGains.h"

#include "Eigen/Core"
#include "ocs2_core/Dimensions.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/misc/Numerics.h"

#include "legged_common_mpc/common/ModelSettings.h"

namespace ocs2::legged {

namespace {

// The first orientation row of [p; e].
constexpr int kOrientationRowStart = kPositionDim;

}  // namespace

StanceFootGainMatrices stanceFootGainMatrices(
    const ModelSettings::FootConstraintConfig& gains) {
  StanceFootGainMatrices matrices;
  matrices.Ax.setZero(kPoseTangentDim, kPoseTangentDim);
  matrices.Av.setZero(kPoseTangentDim, kPoseTangentDim);
  if (!numerics::almost_eq(gains.positionErrorGain_z, /*y=*/0.0)) {
    matrices.Ax(kZAxisIndex, kZAxisIndex) = gains.positionErrorGain_z;
  }
  if (!numerics::almost_eq(gains.orientationErrorGain, /*y=*/0.0)) {
    matrices.Ax.block(kOrientationRowStart, kOrientationRowStart,
                      kRotationTangentDim, kRotationTangentDim) =
        Eigen::MatrixXd::Identity(kRotationTangentDim, kRotationTangentDim) *
        gains.orientationErrorGain;
  }
  matrices.Av(kXAxisIndex, kXAxisIndex) = gains.linearVelocityErrorGain_xy;
  matrices.Av(kYAxisIndex, kYAxisIndex) = gains.linearVelocityErrorGain_xy;
  matrices.Av(kZAxisIndex, kZAxisIndex) = gains.linearVelocityErrorGain_z;
  for (int axis = 0; axis < kRotationTangentDim; ++axis) {
    matrices.Av(kOrientationRowStart + axis, kOrientationRowStart + axis) =
        gains.angularVelocityErrorGain;
  }
  return matrices;
}

}  // namespace ocs2::legged
