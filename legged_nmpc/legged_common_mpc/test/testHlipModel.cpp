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

#include <cmath>
#include <limits>
#include <utility>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"

#include "legged_common_mpc/contact_planning/hlip/HlipModel.h"

namespace ocs2::legged {
namespace {

constexpr scalar_t kTol = 1.0e-9;

/** The cadence and height of the paper's experiments (arXiv:2502.15630, Table
 * I). */
HlipModel makePaperModel() {
  absl::StatusOr<HlipModel> model = HlipModel::Create(0.35, 0.0, 0.62, 9.81);
  ABSL_CHECK_OK(model.status());
  return *std::move(model);
}

/** The pre-impact state after one whole step of length
 * `errPosFootRtWorldEwrtLocal` (A x + B u of the step-to-step map): the impact,
 * then the double support drift, then the single support flow. */
HlipModel::State stepToStep(const HlipModel& model,
                            const HlipModel::State& state,
                            scalar_t errPosFootRtWorldEwrtLocal) {
  const HlipModel::State afterImpact =
      HlipModel::applyStepTransition(state, errPosFootRtWorldEwrtLocal);
  const HlipModel::State afterDrift =
      HlipModel::flowDoubleSupport(afterImpact, model.dspDuration());
  return model.flowSingleSupport(afterDrift, model.sspDuration());
}

/** A cadence with a non-zero double support, which changes every matrix in the
 * step-to-step map. */
HlipModel makeDoubleSupportModel() {
  absl::StatusOr<HlipModel> model = HlipModel::Create(0.3, 0.1, 0.85, 9.81);
  ABSL_CHECK_OK(model.status());
  return *std::move(model);
}

// Every bound of the model is refused, NaN included, instead of ending the
// process.
TEST(HlipModel, createRefusesAnOutOfBoundsCadenceOrPendulum) {
  const scalar_t nan = std::numeric_limits<scalar_t>::quiet_NaN();
  EXPECT_TRUE(HlipModel::Create(/*sspDuration=*/0.3, /*dspDuration=*/0.0,
                                /*nomPosComRtFeetmeanEwrtWorldZ=*/0.85,
                                /*gravity=*/9.81)
                  .ok());
  for (const scalar_t ssp : {0.0, -0.1, nan}) {
    EXPECT_EQ(HlipModel::Create(ssp, /*dspDuration=*/0.0,
                                /*nomPosComRtFeetmeanEwrtWorldZ=*/0.85,
                                /*gravity=*/9.81)
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
  for (const scalar_t dsp : {-0.01, nan}) {
    EXPECT_EQ(HlipModel::Create(/*sspDuration=*/0.3, dsp,
                                /*nomPosComRtFeetmeanEwrtWorldZ=*/0.85,
                                /*gravity=*/9.81)
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
  for (const scalar_t nomPosComRtFeetmeanEwrtWorldZ : {0.0, -0.85, nan}) {
    EXPECT_EQ(HlipModel::Create(/*sspDuration=*/0.3, /*dspDuration=*/0.0,
                                nomPosComRtFeetmeanEwrtWorldZ, /*gravity=*/9.81)
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
  for (const scalar_t gravity : {0.0, -9.81, nan}) {
    EXPECT_EQ(HlipModel::Create(/*sspDuration=*/0.3, /*dspDuration=*/0.0,
                                /*nomPosComRtFeetmeanEwrtWorldZ=*/0.85, gravity)
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(HlipModel, naturalFrequencyAndStepDuration) {
  const HlipModel model = makeDoubleSupportModel();
  EXPECT_NEAR(model.naturalFrequency(), std::sqrt(9.81 / 0.85), kTol);
  EXPECT_NEAR(model.stepDuration(), 0.4, kTol);
}

TEST(HlipModel, deadbeatGainIsNilpotent) {
  // Core property of the H-LIP step controller: A + B K has both eigenvalues
  // at zero, so the error is gone after two steps without a single tuned gain.
  for (const HlipModel& model : {makePaperModel(), makeDoubleSupportModel()}) {
    // A and B of the step-to-step map, column by column.
    HlipModel::Matrix2 stepToStepA;
    stepToStepA.col(0) = stepToStep(model, HlipModel::State(1.0, 0.0),
                                    /*errPosFootRtWorldEwrtLocal=*/0.0);
    stepToStepA.col(1) = stepToStep(model, HlipModel::State(0.0, 1.0),
                                    /*errPosFootRtWorldEwrtLocal=*/0.0);
    const HlipModel::State stepToStepB =
        stepToStep(model, HlipModel::State::Zero(),
                   /*errPosFootRtWorldEwrtLocal=*/1.0);
    const HlipModel::Matrix2 closedLoop =
        stepToStepA + stepToStepB * model.deadbeatGain().transpose();
    EXPECT_NEAR(closedLoop.trace(), 0.0, 1.0e-9);
    EXPECT_NEAR(closedLoop.determinant(), 0.0, 1.0e-9);
    EXPECT_NEAR((closedLoop * closedLoop).norm(), 0.0, 1.0e-9);
  }
}

TEST(HlipModel, periodOneOrbitIsAFixedPoint) {
  const HlipModel model = makePaperModel();
  for (const scalar_t errPosFootRtWorldEwrtLocal : {0.0, 0.15, -0.2}) {
    const HlipModel::State orbit =
        model.periodOneOrbit(errPosFootRtWorldEwrtLocal);
    const HlipModel::State next =
        stepToStep(model, orbit, errPosFootRtWorldEwrtLocal);
    EXPECT_NEAR(next(0), orbit(0), 1.0e-9);
    EXPECT_NEAR(next(1), orbit(1), 1.0e-9);
  }
}

TEST(HlipModel, periodOneOrbitAdvancesByTheStepEveryStep) {
  // The orbit of a commanded velocity covers exactly one step length per step:
  // integrating the velocity the continuous flow produces over one whole step
  // must give back the step length the orbit was built for.
  const HlipModel model = makePaperModel();
  const scalar_t desLinvelComRtWorldEwrtHeadingX = 0.4;
  const scalar_t errPosFootRtWorldEwrtLocal =
      desLinvelComRtWorldEwrtHeadingX * model.stepDuration();
  const HlipModel::State orbit =
      model.periodOneOrbit(errPosFootRtWorldEwrtLocal);
  const HlipModel::State postImpact =
      HlipModel::applyStepTransition(orbit, errPosFootRtWorldEwrtLocal);

  constexpr int kSamples = 20000;
  const scalar_t sampleTime =
      model.sspDuration() / static_cast<scalar_t>(kSamples);
  scalar_t errPosComRtWorldEwrtLocal = model.dspDuration() * postImpact(1);
  const HlipModel::State afterDrift =
      HlipModel::flowDoubleSupport(postImpact, model.dspDuration());
  for (int sample = 0; sample < kSamples; ++sample) {
    const scalar_t start = sampleTime * static_cast<scalar_t>(sample);
    const scalar_t end = start + sampleTime;
    errPosComRtWorldEwrtLocal +=
        0.5 * sampleTime *
        (model.flowSingleSupport(afterDrift, start)(1) +
         model.flowSingleSupport(afterDrift, end)(1));
  }
  EXPECT_NEAR(errPosComRtWorldEwrtLocal, errPosFootRtWorldEwrtLocal, 1.0e-6);
  EXPECT_NEAR(errPosComRtWorldEwrtLocal / model.stepDuration(),
              desLinvelComRtWorldEwrtHeadingX, 1.0e-6);
}

TEST(HlipModel, periodTwoOrbitAlternates) {
  const HlipModel model = makePaperModel();
  const scalar_t leftStep = 0.25;
  const scalar_t rightStep = -0.25;
  const HlipModel::PeriodTwoOrbit orbit =
      model.periodTwoOrbit(leftStep, rightStep);

  const HlipModel::State afterLeft =
      stepToStep(model, orbit.beforeFirstStep, leftStep);
  EXPECT_NEAR(afterLeft(0), orbit.beforeSecondStep(0), 1.0e-9);
  EXPECT_NEAR(afterLeft(1), orbit.beforeSecondStep(1), 1.0e-9);
  const HlipModel::State afterRight =
      stepToStep(model, orbit.beforeSecondStep, rightStep);
  EXPECT_NEAR(afterRight(0), orbit.beforeFirstStep(0), 1.0e-9);
  EXPECT_NEAR(afterRight(1), orbit.beforeFirstStep(1), 1.0e-9);

  // A symmetric lateral orbit stands still on average: the pre-impact positions
  // mirror each other.
  EXPECT_NEAR(orbit.beforeFirstStep(0), -orbit.beforeSecondStep(0), 1.0e-9);
}

TEST(HlipModel, deadbeatControllerRecoversInTwoSteps) {
  const HlipModel model = makeDoubleSupportModel();
  const scalar_t errPosFootRtWorldEwrtLocal = 0.3 * model.stepDuration();
  const HlipModel::State orbit =
      model.periodOneOrbit(errPosFootRtWorldEwrtLocal);

  HlipModel::State state(orbit(0) + 0.08,
                         orbit(1) - 0.25);  // a shove, well away from the orbit
  for (int step = 0; step < 2; ++step) {
    const scalar_t command =
        model.deadbeatStepLength(state, orbit, errPosFootRtWorldEwrtLocal);
    state = stepToStep(model, state, command);
  }
  EXPECT_NEAR(state(0), orbit(0), 1.0e-9);
  EXPECT_NEAR(state(1), orbit(1), 1.0e-9);
}

TEST(HlipModel, deadbeatControllerLeavesTheOrbitAlone) {
  const HlipModel model = makePaperModel();
  const scalar_t errPosFootRtWorldEwrtLocal = 0.18;
  const HlipModel::State orbit =
      model.periodOneOrbit(errPosFootRtWorldEwrtLocal);
  EXPECT_NEAR(
      model.deadbeatStepLength(orbit, orbit, errPosFootRtWorldEwrtLocal),
      errPosFootRtWorldEwrtLocal, kTol);
}

}  // namespace
}  // namespace ocs2::legged
