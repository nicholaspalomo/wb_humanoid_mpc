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

// Unit tests of the locomotion-heuristic FORMULAE, the layer that sums them,
// and the validation of their coefficients - all with hand-built contexts and
// in-memory configurations, so that nothing here needs a robot model. The task
// file's block reaches the configuration through
// locomotionHeuristicConfigFromConfig (test/config/swing/).
//
// Every expected number is derived by hand (the arithmetic is written out
// beside it) rather than by calling the code under test, and each case is
// chosen so that the specific regression named in its comment changes the
// result by far more than the tolerance. The evaluation points are deliberately
// generic - headings off the axes, velocities with both components non-zero,
// feet with different hips, coefficients that all differ - because the
// degenerate points (yaw 0, speed 1, symmetric feet, equal coefficients) are
// exactly where transposed rotations, dropped factors and swapped keys hide.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/base/nullability.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/BipedFeet.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/locomotion_heuristics/BasePoseHeuristic.h"
#include "legged_common_mpc/locomotion_heuristics/FootholdHeuristic.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristicConfig.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristicFactory.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristicFormulation.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristicLayer.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristicModelParameters.h"
#include "legged_common_mpc/locomotion_heuristics/WrenchHeuristic.h"

namespace ocs2::legged {

namespace {

constexpr scalar_t kTol = 1.0e-12;
constexpr scalar_t kMass = 40.0;
constexpr scalar_t kGravityMagnitude = 9.81;
constexpr scalar_t kWeight = kMass * kGravityMagnitude;  // 392.4 N

/**
 * Model constants of a 40 kg robot. The two hips are deliberately NOT mirror
 * images of each other, so that reading the other foot's hip, or the right hip
 * mirrored from the left, is a visible error rather than a coincidence.
 */
LocomotionHeuristicModelParameters testModel() {
  LocomotionHeuristicModelParameters model;
  model.totalMass = kMass;
  model.gravity = kGravityMagnitude;
  model.totalWeight = kWeight;
  model.nomPosComRtFeetmeanEwrtWorldZ = 0.6125;
  model.posHipsRtBaseEwrtHeadingXy[kContactLeftIndex] = vector2_t(0.03, 0.08);
  model.posHipsRtBaseEwrtHeadingXy[kContactRightIndex] = vector2_t(0.01, -0.09);
  return model;
}

/** An environment in which every listed heuristic can act: a positive step
 * width and nothing that makes one inert. */
LocomotionHeuristicEnvironment steppingEnvironment() {
  LocomotionHeuristicEnvironment environment;
  environment.nomPosLfootRtRfootEwrtHeadingY = 0.2;
  return environment;
}

FootholdHeuristicContext leftFoot() {
  FootholdHeuristicContext context;
  context.contactIndex = kContactLeftIndex;
  context.side = 1.0;
  context.measPosComRtFeetmeanEwrtWorldZ = 0.6125;
  return context;
}

FootholdHeuristicContext rightFoot() {
  FootholdHeuristicContext context = leftFoot();
  context.contactIndex = kContactRightIndex;
  context.legIndex = kContactRightIndex;
  context.side = -1.0;
  return context;
}

WrenchHeuristicContext doubleSupport(scalar_t leftDutyFactor,
                                     scalar_t rightDutyFactor) {
  WrenchHeuristicContext context;
  context.contactFlags = {true, true};
  context.numStanceFeet = 2;
  context.stanceDutyFactor = {leftDutyFactor, rightDutyFactor};
  context.totalWeight = kWeight;
  return context;
}

WrenchHeuristicContext leftSingleSupport(scalar_t leftDutyFactor) {
  WrenchHeuristicContext context =
      doubleSupport(leftDutyFactor, leftDutyFactor);
  context.contactFlags = {true, false};
  context.numStanceFeet = 1;
  return context;
}

/*
 * One heuristic, built by the factory and configured, evaluated once. The
 * formula tests go through these rather than the layer so that a failure points
 * at the formula; the layer's own contract (summing, flags) is tested
 * separately. A heuristic that cannot be built or configured is a test failure,
 * and the NaN it returns then fails every comparison made with it.
 */
BasePoseOffset basePoseHeuristicOffsetOf(
    absl::string_view name,
    const LocomotionHeuristicConfig& config,
    const BasePoseHeuristicContext& context) {
  BasePoseOffset nan;
  nan.offsetEulerzyxBaseRtWorldRoll = nan.offsetEulerzyxBaseRtWorldPitch =
      nan.offsetPosBaseRtWorldEwrtWorldZ =
          std::numeric_limits<scalar_t>::quiet_NaN();
  absl::StatusOr<std::unique_ptr<BasePoseHeuristic>> heuristic =
      LocomotionHeuristicFactory::makeBasePoseHeuristic(name);
  if (!heuristic.ok()) {
    ADD_FAILURE() << heuristic.status().message();
    return nan;
  }
  const absl::Status configured = (*heuristic)->configure(config, testModel());
  if (!configured.ok()) {
    ADD_FAILURE() << configured.message();
    return nan;
  }
  return (*heuristic)->offset(context);
}

vector2_t computeNamedOffsetPosFootRtWorldEwrtWorldXy(
    absl::string_view name,
    const LocomotionHeuristicConfig& config,
    const LocomotionHeuristicModelParameters& model,
    const FootholdHeuristicContext& context) {
  vector2_t nan =
      vector2_t::Constant(std::numeric_limits<scalar_t>::quiet_NaN());
  absl::StatusOr<std::unique_ptr<FootholdHeuristic>> heuristic =
      LocomotionHeuristicFactory::makeFootholdHeuristic(name);
  if (!heuristic.ok()) {
    ADD_FAILURE() << heuristic.status().message();
    return nan;
  }
  const absl::Status configured = (*heuristic)->configure(config, model);
  if (!configured.ok()) {
    ADD_FAILURE() << configured.message();
    return nan;
  }
  return (*heuristic)->computeOffsetPosFootRtWorldEwrtWorldXy(context);
}

vector2_t computeNamedOffsetPosFootRtWorldEwrtWorldXy(
    absl::string_view name,
    const LocomotionHeuristicConfig& config,
    const FootholdHeuristicContext& context) {
  return computeNamedOffsetPosFootRtWorldEwrtWorldXy(name, config, testModel(),
                                                     context);
}

vector3_t computeNamedOffsetForceFootEwrtWorld(
    absl::string_view name,
    const LocomotionHeuristicConfig& config,
    const WrenchHeuristicContext& context,
    size_t contactIndex) {
  vector3_t nan =
      vector3_t::Constant(std::numeric_limits<scalar_t>::quiet_NaN());
  absl::StatusOr<std::unique_ptr<WrenchHeuristic>> heuristic =
      LocomotionHeuristicFactory::makeWrenchHeuristic(name);
  if (!heuristic.ok()) {
    ADD_FAILURE() << heuristic.status().message();
    return nan;
  }
  const absl::Status configured = (*heuristic)->configure(config, testModel());
  if (!configured.ok()) {
    ADD_FAILURE() << configured.message();
    return nan;
  }
  return (*heuristic)->computeOffsetForceFootEwrtWorld(context, contactIndex);
}

/** Every LOG(WARNING) issued on any thread while it is alive, in order. */
class WarningLog {
 public:
  WarningLog() {
    EXPECT_CALL(log_, Log(testing::_, testing::_, testing::_))
        .WillRepeatedly([this](absl::LogSeverity severity,
                               const std::string& /*filePath*/,
                               const std::string& message) {
          if (severity == absl::LogSeverity::kWarning) {
            warnings_.push_back(message);
          }
        });
    log_.StartCapturingLogs();
  }

  /** How many of the captured warnings contain `needle`. */
  size_t count(absl::string_view needle) const {
    return static_cast<size_t>(
        std::count_if(warnings_.begin(), warnings_.end(),
                      [needle](const std::string& warning) {
                        return absl::StrContains(warning, needle);
                      }));
  }

  const std::vector<std::string>& warnings() const { return warnings_; }

  /** For failure messages: every warning captured so far. */
  std::string all() const {
    return absl::StrCat("captured warnings:\n",
                        absl::StrJoin(warnings_, "\n---\n"));
  }

 private:
  // Declared before the mock so that it outlives it: the mock stops capturing
  // in its destructor.
  std::vector<std::string> warnings_;
  absl::ScopedMockLog log_;
};

}  // namespace

/*=============================== the layer: several heuristics per channel
 * (H32) ===============================*/

TEST(LocomotionHeuristicFormulas,
     BasePoseOffsetsOfEveryListedHeuristicAreSummedOnEveryChannel) {
  // Every other formula test lists ONE heuristic, so a layer that kept only the
  // last offset (`total = offset(...)`) or an operator+= that dropped or
  // crossed a channel would pass all of them. Here each of the three heuristics
  // contributes to a different mix of channels, and the three totals are each a
  // sum of two non-zero parts.
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation",
                                           "periodic_orientation",
                                           "height_compensation"};
  config.orientationCompensationParameters.rollPerLateralVelocityGain = -0.1;
  config.orientationCompensationParameters.offsetEulerzyxBaseRtWorldRoll = 0.01;
  config.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.04;
  config.orientationCompensationParameters.offsetEulerzyxBaseRtWorldPitch =
      0.005;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldRoll = 0.03;
  config.periodicOrientationParameters.rollPhaseRate = 2.0 * std::numbers::pi;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldPitch = 0.02;
  config.periodicOrientationParameters.pitchPhaseRate = 4.0 * std::numbers::pi;
  config.heightCompensation.heightPerSpeedSquaredGain = -0.01;
  config.heightCompensation.heightPerSpeedGain = -0.02;
  config.heightCompensation.offsetPosBaseRtWorldEwrtWorldZ = 0.005;

  BasePoseHeuristicContext context;
  context.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(1.0, 0.2);
  context.gaitPhase = 0.125;
  // orientation:  roll  = -0.1 * 0.2 + 0.01 = -0.01          pitch = 0.04 * 1.0
  // + 0.005 = 0.045 periodic:     roll  = 0.03 sin(2 pi / 8) = 0.0212132034
  // pitch = 0.02 sin(4 pi / 8) = 0.02 height:       |v| = sqrt(1.04);  dz =
  // -0.01 * 1.04 - 0.02 * sqrt(1.04) + 0.005 = -0.0257960781
  const scalar_t expectedOffsetEulerzyxBaseRtWorldRoll =
      -0.01 + 0.03 * std::sqrt(0.5);
  const scalar_t expectedOffsetEulerzyxBaseRtWorldPitch = 0.065;
  const scalar_t expectedOffsetPosBaseRtWorldEwrtWorldZ = -0.025796078054371143;

  // Addition is commutative, which is what makes the order of the task-file
  // list documentary: both orders must agree.
  for (const std::vector<std::string>& order :
       {config.formulation.basePoseHeuristics,
        std::vector<std::string>{"height_compensation", "periodic_orientation",
                                 "orientation_compensation"}}) {
    LocomotionHeuristicConfig ordered = config;
    ordered.formulation.basePoseHeuristics = order;
    absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(ordered, testModel(),
                                         steppingEnvironment());
    ASSERT_TRUE(layer.ok()) << layer.status().message();
    const BasePoseOffset offset = (*layer)->basePoseHeuristicOffset(context);
    const std::string listed = absl::StrJoin(order, ", ");
    EXPECT_NEAR(offset.offsetEulerzyxBaseRtWorldRoll,
                expectedOffsetEulerzyxBaseRtWorldRoll, 1.0e-12)
        << listed;
    EXPECT_NEAR(offset.offsetEulerzyxBaseRtWorldPitch,
                expectedOffsetEulerzyxBaseRtWorldPitch, 1.0e-12)
        << listed;
    EXPECT_NEAR(offset.offsetPosBaseRtWorldEwrtWorldZ,
                expectedOffsetPosBaseRtWorldEwrtWorldZ, 1.0e-12)
        << listed;
  }
}

TEST(LocomotionHeuristicFormulas,
     FootholdOffsetsOfEveryListedHeuristicAreSummed) {
  LocomotionHeuristicConfig config;
  config.formulation.footholdHeuristics = {
      "hip_centered_stepping", "translational_stepping", "capture_point"};
  config.translationalStepping.forwardPerForwardVelocityGain = 0.2;

  FootholdHeuristicContext context = leftFoot();
  context.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.0);
  context.prevCmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.0);
  context.measProxyLinvelComRtWorldEwrtWorldXy = vector2_t(1.1, 0.0);
  // hip:            the left hip, (0.03, 0.08), at yaw 0
  // translational:  0.2 * 1.0 = 0.2 forward
  // capture point:  sqrt(0.6125 / 9.81) * (1.1 - 1.0) = 0.0249872547 forward
  const vector2_t expected(0.03 + 0.2 + 0.024987254651223631, 0.08);

  for (const std::vector<std::string>& order :
       {config.formulation.footholdHeuristics,
        std::vector<std::string>{"capture_point", "translational_stepping",
                                 "hip_centered_stepping"}}) {
    LocomotionHeuristicConfig ordered = config;
    ordered.formulation.footholdHeuristics = order;
    absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(ordered, testModel(),
                                         steppingEnvironment());
    ASSERT_TRUE(layer.ok()) << layer.status().message();
    const vector2_t offsetPosFootRtWorldEwrtWorldXy =
        (*layer)->computeOffsetPosFootRtWorldEwrtWorldXy(context);
    EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.x(), expected.x(), 1.0e-12)
        << absl::StrJoin(order, ", ");
    EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.y(), expected.y(), 1.0e-12)
        << absl::StrJoin(order, ", ");
  }
}

TEST(LocomotionHeuristicFormulas,
     WrenchOffsetsOfEveryListedHeuristicAreSummed) {
  LocomotionHeuristicConfig config;
  config.formulation.wrenchHeuristics = {"impulse_scaling",
                                         "centripetal_acceleration"};

  WrenchHeuristicContext context = doubleSupport(0.6, 0.6);
  context.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(2.0, 0.0);
  context.cmdRateYawBaseRtWorld = 0.5;
  // impulse scaling:  W / (2 * 0.6) - W / 2 = 327 - 196.2 = 130.8 N, vertical
  // centripetal:      m psidot v_x / n = 40 * 0.5 * 2 / 2 = 20 N along +y (the
  // clamp, 0.3 W = 117.72 N, does not bind)
  for (const std::vector<std::string>& order :
       {config.formulation.wrenchHeuristics,
        std::vector<std::string>{"centripetal_acceleration",
                                 "impulse_scaling"}}) {
    LocomotionHeuristicConfig ordered = config;
    ordered.formulation.wrenchHeuristics = order;
    absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(ordered, testModel(),
                                         steppingEnvironment());
    ASSERT_TRUE(layer.ok()) << layer.status().message();
    const vector3_t offsetForceFootEwrtWorld =
        (*layer)->computeOffsetForceFootEwrtWorld(context, kContactLeftIndex);
    EXPECT_NEAR(offsetForceFootEwrtWorld.x(), 0.0, 1.0e-9)
        << absl::StrJoin(order, ", ");
    EXPECT_NEAR(offsetForceFootEwrtWorld.y(), 20.0, 1.0e-9)
        << absl::StrJoin(order, ", ");
    EXPECT_NEAR(offsetForceFootEwrtWorld.z(), 130.8, 1.0e-9)
        << absl::StrJoin(order, ", ");
  }
}

TEST(LocomotionHeuristicFormulas,
     AnchorFlagIsSetWhereverTheHipHeuristicSitsInTheList) {
  // An overwrite (`footholdMovesAnchor_ = heuristic->movesAnchor()`) instead of
  // an OR leaves the flag false whenever hip_centered_stepping is not LAST, and
  // the reference manager then adds a hip offset measured from the base to the
  // stance-foot anchor - landing the foot a hip's width beside where it should.
  const std::vector<std::vector<std::string>> withHip{
      {"hip_centered_stepping", "capture_point"},
      {"capture_point", "hip_centered_stepping"},
      {"translational_stepping", "hip_centered_stepping", "capture_point"}};
  for (const std::vector<std::string>& foothold : withHip) {
    LocomotionHeuristicConfig config;
    config.formulation.footholdHeuristics = foothold;
    absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(config, testModel(),
                                         steppingEnvironment());
    ASSERT_TRUE(layer.ok()) << layer.status().message();
    EXPECT_TRUE((*layer)->footholdMovesAnchor())
        << absl::StrJoin(foothold, ", ");
  }

  // And not set by anything else, or the flag would be vacuously true.
  LocomotionHeuristicConfig withoutHip;
  withoutHip.formulation.footholdHeuristics = {
      "capture_point", "translational_stepping", "in_place_turning",
      "high_speed_turning"};
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(withoutHip, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();
  EXPECT_FALSE((*layer)->footholdMovesAnchor());
}

TEST(LocomotionHeuristicFormulas,
     WorldFrameFlagIsSetWhereverTheCentripetalHeuristicSitsInTheList) {
  // The same overwrite bug for wrenchHeuristicsNeedWorldFrame_ would send a
  // horizontal force down the input-only, vertical-only path and pass it to the
  // basis-vector parameterization in the wrong frame.
  for (const std::vector<std::string>& wrenchHeuristics :
       {std::vector<std::string>{"centripetal_acceleration", "impulse_scaling"},
        std::vector<std::string>{"impulse_scaling",
                                 "centripetal_acceleration"}}) {
    LocomotionHeuristicConfig config;
    config.formulation.wrenchHeuristics = wrenchHeuristics;
    absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(config, testModel(),
                                         steppingEnvironment());
    ASSERT_TRUE(layer.ok()) << layer.status().message();
    EXPECT_TRUE((*layer)->wrenchHeuristicsNeedWorldFrame())
        << absl::StrJoin(wrenchHeuristics, ", ");
  }

  LocomotionHeuristicConfig verticalOnly;
  verticalOnly.formulation.wrenchHeuristics = {"impulse_scaling"};
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(verticalOnly, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();
  EXPECT_FALSE((*layer)->wrenchHeuristicsNeedWorldFrame())
      << "a vertical force must keep the cheap path";
}

TEST(LocomotionHeuristicFormulas,
     FormulationWarnsAboutEitherHalfOfBledtsFootPlacementOnItsOwn) {
  // hip_centered_stepping is the base term the others are summed onto (figure
  // 4-8). Listing it alone, or listing the others without it, is legal but is
  // not the sum the dissertation validates, so each is reported - and the full
  // sum is not.
  LocomotionHeuristicFormulation hipAlone;
  hipAlone.footholdHeuristics = {"hip_centered_stepping"};
  const std::vector<std::string> hipAloneWarnings = hipAlone.warnings();
  ASSERT_EQ(hipAloneWarnings.size(), 1u)
      << absl::StrJoin(hipAloneWarnings, "\n");
  EXPECT_TRUE(absl::StrContains(hipAloneWarnings.front(),
                                "lists only 'hip_centered_stepping'"))
      << hipAloneWarnings.front();
  EXPECT_TRUE(
      absl::StrContains(hipAloneWarnings.front(), "translational_stepping"))
      << "the warning must say what to add";

  LocomotionHeuristicFormulation withoutHip;
  withoutHip.footholdHeuristics = {"capture_point"};
  const std::vector<std::string> withoutHipWarnings = withoutHip.warnings();
  ASSERT_EQ(withoutHipWarnings.size(), 1u)
      << absl::StrJoin(withoutHipWarnings, "\n");
  EXPECT_TRUE(absl::StrContains(withoutHipWarnings.front(),
                                "does not list 'hip_centered_stepping'"))
      << withoutHipWarnings.front();

  LocomotionHeuristicFormulation both;
  both.footholdHeuristics = {"hip_centered_stepping", "translational_stepping"};
  EXPECT_TRUE(both.warnings().empty()) << absl::StrJoin(both.warnings(), "\n");

  // The other two channels have no such pairing, and an empty foothold list has
  // nothing to warn about.
  LocomotionHeuristicFormulation noFoothold;
  noFoothold.basePoseHeuristics = {"orientation_compensation"};
  noFoothold.wrenchHeuristics = {"impulse_scaling"};
  EXPECT_TRUE(noFoothold.warnings().empty())
      << absl::StrJoin(noFoothold.warnings(), "\n");
}

/*========================================= foothold formulae (H34, H35)
 * ========================================*/

TEST(LocomotionHeuristicFormulas,
     TranslationalSteppingAppliesItsLawInTheBaseFrameOffTheAxes) {
  // At yaw pi/2 walking along the heading - the only rotated case the older
  // test has - rotating by +yaw then -yaw instead of -yaw then +yaw gives the
  // same answer. Off the axes, with a velocity that is NOT along the heading
  // and different forward and lateral coefficients, it does not.
  LocomotionHeuristicConfig config;
  config.translationalStepping.forwardPerForwardVelocityGain = 0.25;
  config.translationalStepping.offsetPosFootRtWorldEwrtHeadingX = 0.02;
  config.translationalStepping.lateralPerLateralVelocityGain = 0.1;
  config.translationalStepping.offsetPosFootRtWorldEwrtHeadingY = 0.05;

  // Base-frame velocity R(-pi/3) (0.4, 0.9) = (0.9794228634, 0.1035898385).
  //   left:  base offset (0.25 * 0.97942 + 0.02, 0.1 * 0.10359 + 0.05) -> world
  //   (0.0801554446, 0.2595512702) right: base offset (0.25 * 0.97942 + 0.02,
  //   0.1 * 0.10359 - 0.05) -> world (0.1667579849, 0.2095512702)
  // The transposed-rotation mutant gives (0.0498, 0.1729) for the left foot;
  // dropping `side` from the lateral constant gives the right foot the left
  // foot's answer; putting `side` on the velocity term moves the right foot to
  // (0.1847, 0.1992).
  FootholdHeuristicContext left = leftFoot();
  left.yawBaseRtWorld = std::numbers::pi / 3.0;
  left.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.4, 0.9);
  FootholdHeuristicContext right = rightFoot();
  right.yawBaseRtWorld = std::numbers::pi / 3.0;
  right.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.4, 0.9);

  const vector2_t offsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, left);
  const vector2_t offsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, right);
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.x(), 0.080155444566227696,
              1.0e-9);
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.y(), 0.25955127018922197,
              1.0e-9);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.x(), 0.16675798494467156,
              1.0e-9);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.y(), 0.20955127018922193,
              1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     TranslationalSteppingLeadGrowsWithTheStanceAboutToBegin) {
  // a1 = Bledt's constant + fraction * T_stance, separately for the two axes.
  // The fractions differ from each other (0.5 forward, 0.25 lateral) so that
  // reading one for the other is visible, and the heading is off the axes.
  LocomotionHeuristicConfig config;
  config.translationalStepping.forwardPerForwardVelocityGain = 0.1;
  config.translationalStepping.forwardStanceFraction = 0.5;
  config.translationalStepping.offsetPosFootRtWorldEwrtHeadingX = 0.01;
  config.translationalStepping.lateralPerLateralVelocityGain = 0.05;
  config.translationalStepping.lateralStanceFraction = 0.25;
  config.translationalStepping.offsetPosFootRtWorldEwrtHeadingY = 0.03;

  FootholdHeuristicContext left = leftFoot();
  left.yawBaseRtWorld = std::numbers::pi / 6.0;
  left.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.8, 0.3);
  FootholdHeuristicContext right = rightFoot();
  right.yawBaseRtWorld = std::numbers::pi / 6.0;
  right.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.8, 0.3);

  // T_stance = 0.6 s: forward gain 0.1 + 0.5 * 0.6 = 0.4, lateral gain 0.05 +
  // 0.25 * 0.6 = 0.2, applied to the base-frame velocity R(-pi/6) (0.8, 0.3)
  // and rotated back by pi/6.
  left.stanceDuration = 0.6;
  right.stanceDuration = 0.6;
  const vector2_t longOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, left);
  const vector2_t longOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, right);
  EXPECT_NEAR(longOffsetPosLfootRtWorldEwrtWorldXy.x(), 0.29964101615137761,
              1.0e-9);
  EXPECT_NEAR(longOffsetPosLfootRtWorldEwrtWorldXy.y(), 0.17526279441628825,
              1.0e-9);
  EXPECT_NEAR(longOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.32964101615137759,
              1.0e-9);
  EXPECT_NEAR(longOffsetPosRfootRtWorldEwrtWorldXy.y(), 0.12330127018922195,
              1.0e-9);

  // T_stance = 0 (what the context stores when the schedule does not specify)
  // is exactly Bledt's constant form: gains 0.1 and 0.05.
  left.stanceDuration = 0.0;
  right.stanceDuration = 0.0;
  const vector2_t constantOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, left);
  const vector2_t constantOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  config, right);
  EXPECT_NEAR(constantOffsetPosLfootRtWorldEwrtWorldXy.x(),
              0.070155444566227701, 1.0e-9);
  EXPECT_NEAR(constantOffsetPosLfootRtWorldEwrtWorldXy.y(), 0.06705127018922194,
              1.0e-9);
  EXPECT_NEAR(constantOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.10015544456622769,
              1.0e-9);
  EXPECT_NEAR(constantOffsetPosRfootRtWorldEwrtWorldXy.y(),
              0.015089745962155614, 1.0e-9);

  // ...and the stance fractions are the ONLY thing the stance duration reaches:
  // with them at zero, a long stance gives the constant form too.
  LocomotionHeuristicConfig bledt = config;
  bledt.translationalStepping.forwardStanceFraction = 0.0;
  bledt.translationalStepping.lateralStanceFraction = 0.0;
  left.stanceDuration = 0.6;
  const vector2_t bledtOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("translational_stepping",
                                                  bledt, left);
  EXPECT_NEAR(bledtOffsetPosLfootRtWorldEwrtWorldXy.x(), 0.070155444566227701,
              1.0e-9);
  EXPECT_NEAR(bledtOffsetPosLfootRtWorldEwrtWorldXy.y(), 0.06705127018922194,
              1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     InPlaceTurningRotatesItsBaseFrameOffsetIntoTheWorld) {
  // Evaluated at yaw pi/2, where dropping the final rotation applies the
  // fore-aft lead along the world's x axis.
  LocomotionHeuristicConfig config;
  config.inPlaceTurning.forwardPerYawRate = 0.05;
  config.inPlaceTurning.lateralPerYawRate = 0.02;
  config.inPlaceTurning.offsetPosFootRtWorldEwrtHeadingY = 0.03;

  FootholdHeuristicContext left = leftFoot();
  left.yawBaseRtWorld = std::numbers::pi / 2.0;
  left.cmdRateYawBaseRtWorld = 1.0;
  FootholdHeuristicContext right = rightFoot();
  right.yawBaseRtWorld = std::numbers::pi / 2.0;
  right.cmdRateYawBaseRtWorld = 1.0;

  // left:  base (-0.05 * 1, 0.02 * 1 + 0.03) = (-0.05, 0.05)  -> world R(pi/2)
  // = (-0.05, -0.05) right: base (+0.05 * 1, 0.02 * 1 - 0.03) = (0.05, -0.01)
  // -> world (0.01, 0.05) Without the rotation the left foot would get (-0.05,
  // 0.05); an unsigned lateral constant would give the right foot
  // (-0.05, 0.05); a signed lateral RATE would give it (0.05, 0.05) rather than
  // (0.01, 0.05).
  const vector2_t offsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  left);
  const vector2_t offsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  right);
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.x(), -0.05, 1.0e-9);
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.y(), -0.05, 1.0e-9);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.x(), 0.01, 1.0e-9);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.y(), 0.05, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     InPlaceTurningLeverGrowsWithTheStanceAboutToBegin) {
  // forward = -side (a1 + lever * T_stance) psidot + a0. The constant a0 is NOT
  // signed per foot.
  LocomotionHeuristicConfig config;
  config.inPlaceTurning.forwardPerYawRate = 0.05;
  config.inPlaceTurning.forwardStanceLever = 0.1;
  config.inPlaceTurning.offsetPosFootRtWorldEwrtHeadingX = 0.01;
  config.inPlaceTurning.lateralPerYawRate = 0.02;
  config.inPlaceTurning.offsetPosFootRtWorldEwrtHeadingY = 0.03;

  FootholdHeuristicContext left = leftFoot();
  left.yawBaseRtWorld = std::numbers::pi / 2.0;
  left.cmdRateYawBaseRtWorld = 1.0;
  FootholdHeuristicContext right = rightFoot();
  right.yawBaseRtWorld = std::numbers::pi / 2.0;
  right.cmdRateYawBaseRtWorld = 1.0;

  // T_stance = 0.5 s: gain 0.05 + 0.1 * 0.5 = 0.1.
  //   left:  base (-0.1 + 0.01, 0.02 + 0.03) = (-0.09, 0.05) -> world (-0.05,
  //   -0.09) right: base ( 0.1 + 0.01, 0.02 - 0.03) = (0.11, -0.01) -> world
  //   (0.01, 0.11)
  left.stanceDuration = 0.5;
  right.stanceDuration = 0.5;
  const vector2_t longOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  left);
  const vector2_t longOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  right);
  EXPECT_NEAR(longOffsetPosLfootRtWorldEwrtWorldXy.x(), -0.05, 1.0e-9);
  EXPECT_NEAR(longOffsetPosLfootRtWorldEwrtWorldXy.y(), -0.09, 1.0e-9);
  EXPECT_NEAR(longOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.01, 1.0e-9);
  EXPECT_NEAR(longOffsetPosRfootRtWorldEwrtWorldXy.y(), 0.11, 1.0e-9);

  // T_stance = 0 is Bledt's constant form, gain 0.05:
  //   left:  base (-0.05 + 0.01, 0.05) = (-0.04, 0.05) -> world (-0.05, -0.04)
  //   right: base ( 0.05 + 0.01, -0.01) = (0.06, -0.01) -> world (0.01, 0.06)
  left.stanceDuration = 0.0;
  right.stanceDuration = 0.0;
  const vector2_t constantOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  left);
  const vector2_t constantOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("in_place_turning", config,
                                                  right);
  EXPECT_NEAR(constantOffsetPosLfootRtWorldEwrtWorldXy.x(), -0.05, 1.0e-9);
  EXPECT_NEAR(constantOffsetPosLfootRtWorldEwrtWorldXy.y(), -0.04, 1.0e-9);
  EXPECT_NEAR(constantOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.01, 1.0e-9);
  EXPECT_NEAR(constantOffsetPosRfootRtWorldEwrtWorldXy.y(), 0.06, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     HighSpeedTurningUsesBothCrossTermsAtAnyHeading) {
  // Different forward and lateral coefficients, so a missing rotation cannot
  // hide behind the rotation-equivariance of an isotropic cross product.
  LocomotionHeuristicConfig config;
  config.highSpeedTurning.forwardPerCrossTerm = 0.1;
  config.highSpeedTurning.offsetPosFootRtWorldEwrtHeadingX = 0.01;
  config.highSpeedTurning.lateralPerCrossTerm = 0.2;
  config.highSpeedTurning.offsetPosFootRtWorldEwrtHeadingY = 0.03;

  // Facing +y (yaw pi/2), walking +y at 2 m/s and turning left at 1 rad/s. In
  // the base frame v = (2, 0), so v x omega = (0, -2):
  //   left:  base (0.01, 0.2 * -2 + 0.03) = (0.01, -0.37) -> world (0.37, 0.01)
  //   right: base (0.01, 0.2 * -2 - 0.03) = (0.01, -0.43) -> world (0.43, 0.01)
  // Both are thrown to world +x: OUTSIDE a counter-clockwise turn centered to
  // the robot's left, i.e. at -x.
  FootholdHeuristicContext left = leftFoot();
  left.yawBaseRtWorld = std::numbers::pi / 2.0;
  left.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 2.0);
  left.cmdRateYawBaseRtWorld = 1.0;
  FootholdHeuristicContext right = rightFoot();
  right.yawBaseRtWorld = std::numbers::pi / 2.0;
  right.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 2.0);
  right.cmdRateYawBaseRtWorld = 1.0;
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning",
                                                          config, left)
                  .x(),
              0.37, 1.0e-9);
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning",
                                                          config, left)
                  .y(),
              0.01, 1.0e-9);
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning",
                                                          config, right)
                  .x(),
              0.43, 1.0e-9);
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning",
                                                          config, right)
                  .y(),
              0.01, 1.0e-9);

  // The FORWARD cross term, v_y psidot, is zero whenever the velocity is along
  // the heading. Sidestepping left at 1.5 m/s while turning left at 0.8 rad/s
  // it is +1.2, so forward = 0.1 * 1.2 + 0.01 = 0.13; flipping its sign gives
  // -0.11.
  FootholdHeuristicContext sidestepping = leftFoot();
  sidestepping.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 1.5);
  sidestepping.cmdRateYawBaseRtWorld = 0.8;
  const vector2_t sidestepOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning", config,
                                                  sidestepping);
  EXPECT_NEAR(sidestepOffsetPosLfootRtWorldEwrtWorldXy.x(), 0.13, 1.0e-9);
  EXPECT_NEAR(sidestepOffsetPosLfootRtWorldEwrtWorldXy.y(), 0.03, 1.0e-9);

  // Everything at once, off the axes: yaw 0.4, v = (1.0, 0.5), psidot 0.7.
  FootholdHeuristicContext generalLeft = leftFoot();
  generalLeft.yawBaseRtWorld = 0.4;
  generalLeft.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.5);
  generalLeft.cmdRateYawBaseRtWorld = 0.7;
  FootholdHeuristicContext generalRight = rightFoot();
  generalRight.yawBaseRtWorld = 0.4;
  generalRight.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.5);
  generalRight.cmdRateYawBaseRtWorld = 0.7;
  const vector2_t generalOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning", config,
                                                  generalLeft);
  const vector2_t generalOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("high_speed_turning", config,
                                                  generalRight);
  EXPECT_NEAR(generalOffsetPosLfootRtWorldEwrtWorldXy.x(), 0.062943155438677234,
              1.0e-9);
  EXPECT_NEAR(generalOffsetPosLfootRtWorldEwrtWorldXy.y(), -0.11041245317471936,
              1.0e-9);
  EXPECT_NEAR(generalOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.086308255977196269,
              1.0e-9);
  EXPECT_NEAR(generalOffsetPosRfootRtWorldEwrtWorldXy.y(), -0.16567611281489247,
              1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     HipCenteredSteppingAppliesEachScaleToItsOwnAxisAndFoot) {
  // Atlas ships lateralScale 2.528, so ignoring it, or swapping it with the
  // longitudinal one, changes its stance by centimeters. With both scales at 1
  // and hip x = 0 (the older test), neither would be visible.
  LocomotionHeuristicConfig config;
  config.hipCenteredStepping.lateralScale = 2.0;
  config.hipCenteredStepping.longitudinalScale = 0.5;

  // left hip (0.03, 0.08) -> (0.5 * 0.03, 2.0 * 0.08) = (0.015, 0.16)
  // right hip (0.01, -0.09) -> (0.005, -0.18); the swapped-scale mutant gives
  // (0.06, 0.04) for the left foot.
  const vector2_t offsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("hip_centered_stepping",
                                                  config, leftFoot());
  const vector2_t offsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("hip_centered_stepping",
                                                  config, rightFoot());
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.x(), 0.015, 1.0e-12);
  EXPECT_NEAR(offsetPosLfootRtWorldEwrtWorldXy.y(), 0.16, 1.0e-12);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.x(), 0.005, 1.0e-12);
  EXPECT_NEAR(offsetPosRfootRtWorldEwrtWorldXy.y(), -0.18, 1.0e-12);

  // At yaw pi/3 the scaled hip is rotated into the world, and the predicted
  // base position (which the reference manager adds back as the anchor) must
  // not leak into the offset.
  FootholdHeuristicContext turnedLeft = leftFoot();
  turnedLeft.yawBaseRtWorld = std::numbers::pi / 3.0;
  turnedLeft.posBaseRtWorldEwrtWorldXy = vector2_t(5.0, -3.0);
  FootholdHeuristicContext turnedRight = rightFoot();
  turnedRight.yawBaseRtWorld = std::numbers::pi / 3.0;
  turnedRight.posBaseRtWorldEwrtWorldXy = vector2_t(5.0, -3.0);
  const vector2_t turnedOffsetPosLfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("hip_centered_stepping",
                                                  config, turnedLeft);
  const vector2_t turnedOffsetPosRfootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("hip_centered_stepping",
                                                  config, turnedRight);
  // R(pi/3) (0.015, 0.16) = (0.0075 - 0.13856406, 0.01299038 + 0.08)
  EXPECT_NEAR(turnedOffsetPosLfootRtWorldEwrtWorldXy.x(), -0.13106406460551018,
              1.0e-9);
  EXPECT_NEAR(turnedOffsetPosLfootRtWorldEwrtWorldXy.y(), 0.09299038105676659,
              1.0e-9);
  // R(pi/3) (0.005, -0.18)
  EXPECT_NEAR(turnedOffsetPosRfootRtWorldEwrtWorldXy.x(), 0.15838457268119893,
              1.0e-9);
  EXPECT_NEAR(turnedOffsetPosRfootRtWorldEwrtWorldXy.y(), -0.08566987298107781,
              1.0e-9);
}

/*============================================ capture point (H41)
 * ============================================*/

TEST(LocomotionHeuristicFormulas,
     CapturePointPrefersTheOverrideThenTheMeasurementThenTheNominalHeight) {
  // The older fixture has the measured and the nominal height both at 0.6125,
  // gain 1 and no override, so "always use the nominal", "ignore the override"
  // and "drop the gain" all pass it. Here each of the four is distinguishable:
  // measured 0.9, override 0.4, nominal 0.6125, gain 0.5, gravity 3.
  const scalar_t error = 0.5;  // measured 0.5 m/s forward, commanded 0
  FootholdHeuristicContext pushed = leftFoot();
  pushed.measProxyLinvelComRtWorldEwrtWorldXy = vector2_t(error, 0.0);
  pushed.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t::Zero();
  pushed.measPosComRtFeetmeanEwrtWorldZ = 0.9;

  LocomotionHeuristicConfig config;
  // (a) the measured height: sqrt(0.9 / 9.81) * 0.5 = 0.1514456332
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                          config, pushed)
                  .x(),
              0.15144563320384566, 1.0e-9);
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                          config, pushed)
                  .y(),
              0.0, kTol);

  // (b) a positive override wins over the measurement: sqrt(0.4 / 9.81) * 0.5 =
  // 0.1009637555
  LocomotionHeuristicConfig overridden = config;
  overridden.capturePoint.overridePosComRtFeetmeanEwrtWorldZ = 0.4;
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                          overridden, pushed)
                  .x(),
              0.10096375546923045, 1.0e-9);

  // (c) a non-positive measurement falls back to the model's nominal:
  // sqrt(0.6125 / 9.81) * 0.5 = 0.1249362733. Both zero and a NEGATIVE
  // measurement: trusting -0.3 would take the square root of a negative height
  // and put a NaN foothold in front of the solver, and returning zero for it
  // instead of falling back would leave the push unanswered.
  for (const scalar_t measured : {0.0, -0.3}) {
    FootholdHeuristicContext unmeasured = pushed;
    unmeasured.measPosComRtFeetmeanEwrtWorldZ = measured;
    EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                            config, unmeasured)
                    .x(),
                0.12493627325611814, 1.0e-9)
        << "measured " << measured;
  }

  // (d) the gain multiplies: 0.5 * 0.1514456332 = 0.0757228166
  LocomotionHeuristicConfig halfGain = config;
  halfGain.capturePoint.gain = 0.5;
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                          halfGain, pushed)
                  .x(),
              0.07572281660192283, 1.0e-9);

  // gravity is the model's: sqrt(0.9 / 3) * 0.5 = 0.2738612788, with the 0.25 m
  // clamp opened so it cannot bind
  LocomotionHeuristicConfig unclamped = config;
  unclamped.capturePoint.maxNormOffsetPosFootRtWorldEwrtWorldXy = 1.0;
  LocomotionHeuristicModelParameters lowGravity = testModel();
  lowGravity.gravity = 3.0;
  EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy(
                  "capture_point", unclamped, lowGravity, pushed)
                  .x(),
              0.27386127875258304, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas, CapturePointIsSilentOnAPerfectlyTrackedTurn) {
  // A robot tracking a turning command exactly: at the solve it moves at the
  // command of the solve, v_0, and the command at the touch-down has turned
  // with the robot, R_z(psidot dt) v_0. The velocity error is zero, so the
  // capture point must be zero at every speed, rate and look-ahead - not k
  // sqrt(z / g) (v_0 - R_z(psidot dt) v_0), which on Atlas at 1 m/s, 1 rad/s
  // and 0.45 s is a spurious 0.15 m step outwards.
  const LocomotionHeuristicConfig config;
  for (const scalar_t cmdSpeedBaseRtWorld : {0.3, 1.0, 1.6}) {
    for (const scalar_t cmdRateYawBaseRtWorld : {-1.2, 0.5, 1.0}) {
      for (const scalar_t lookAhead : {0.1, 0.45, 0.8}) {
        for (const scalar_t prevCmdYawHeadingRtWorld : {0.0, 0.7, -2.4}) {
          const vector2_t prevCmdLinvelBaseRtWorldEwrtWorldXy =
              cmdSpeedBaseRtWorld *
              vector2_t(std::cos(prevCmdYawHeadingRtWorld),
                        std::sin(prevCmdYawHeadingRtWorld));
          const scalar_t cmdYawHeadingRtWorld =
              prevCmdYawHeadingRtWorld + cmdRateYawBaseRtWorld * lookAhead;
          FootholdHeuristicContext tracking = leftFoot();
          tracking.measProxyLinvelComRtWorldEwrtWorldXy =
              prevCmdLinvelBaseRtWorldEwrtWorldXy;
          tracking.prevCmdLinvelBaseRtWorldEwrtWorldXy =
              prevCmdLinvelBaseRtWorldEwrtWorldXy;
          tracking.cmdLinvelBaseRtWorldEwrtWorldXy =
              cmdSpeedBaseRtWorld * vector2_t(std::cos(cmdYawHeadingRtWorld),
                                              std::sin(cmdYawHeadingRtWorld));
          tracking.cmdRateYawBaseRtWorld = cmdRateYawBaseRtWorld;
          const vector2_t offsetPosFootRtWorldEwrtWorldXy =
              computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point",
                                                          config, tracking);
          EXPECT_LT(offsetPosFootRtWorldEwrtWorldXy.norm(), 1.0e-12)
              << "v " << cmdSpeedBaseRtWorld << ", psidot "
              << cmdRateYawBaseRtWorld << ", dt " << lookAhead << ": "
              << offsetPosFootRtWorldEwrtWorldXy.transpose();
        }
      }
    }
  }

  // Positive control: the same robot measured slower than the command of the
  // solve does step - into the error, and by the error alone, whatever the
  // command at the touch-down is.
  FootholdHeuristicContext slow = leftFoot();
  slow.prevCmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.0);
  slow.measProxyLinvelComRtWorldEwrtWorldXy = vector2_t(0.8, 0.0);
  slow.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 1.0);
  const scalar_t expected = std::sqrt(0.6125 / kGravityMagnitude) * (0.8 - 1.0);
  const vector2_t offsetPosFootRtWorldEwrtWorldXy =
      computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point", config,
                                                  slow);
  EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.x(), expected, 1.0e-12);
  EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.y(), 0.0, 1.0e-12);
}

TEST(LocomotionHeuristicFormulas,
     CapturePointIsSilentWithNoUsablePendulumHeight) {
  // Neither the measurement (-1) nor the nominal is usable, so there is no
  // pendulum time constant and the heuristic must say nothing. A nominal of
  // exactly 0 cannot catch a missing guard - sqrt(0 / g) is a time constant of
  // 0, and the offset is zero with or without it - so the nominal here is one
  // the guard is actually needed for: negative, or NaN (a model that never set
  // it). Without the guard, sqrt of either is NaN and a NaN foothold reaches
  // the solver, which fails the comparisons below.
  const LocomotionHeuristicConfig config;
  FootholdHeuristicContext pushed = leftFoot();
  pushed.measProxyLinvelComRtWorldEwrtWorldXy = vector2_t(0.5, 0.0);
  for (const scalar_t nominal :
       {-0.2, std::numeric_limits<scalar_t>::quiet_NaN()}) {
    LocomotionHeuristicModelParameters noNominal = testModel();
    noNominal.nomPosComRtFeetmeanEwrtWorldZ = nominal;
    pushed.measPosComRtFeetmeanEwrtWorldZ = -1.0;
    const vector2_t offsetPosFootRtWorldEwrtWorldXy =
        computeNamedOffsetPosFootRtWorldEwrtWorldXy("capture_point", config,
                                                    noNominal, pushed);
    EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.x(), 0.0, kTol)
        << "nominal " << nominal;
    EXPECT_NEAR(offsetPosFootRtWorldEwrtWorldXy.y(), 0.0, kTol)
        << "nominal " << nominal;

    // Positive control: the same push with a usable measured height does step,
    // sqrt(0.9 / 9.81) * 0.5.
    pushed.measPosComRtFeetmeanEwrtWorldZ = 0.9;
    EXPECT_NEAR(computeNamedOffsetPosFootRtWorldEwrtWorldXy(
                    "capture_point", config, noNominal, pushed)
                    .x(),
                0.15144563320384566, 1.0e-9)
        << "nominal " << nominal;
  }
}

/*========================================= contact-wrench formulae (H36, H40)
 * ========================================*/

TEST(LocomotionHeuristicFormulas,
     CentripetalForceInSingleSupportPointsIntoTheTurnAlongX) {
  // The older test walks along +x, where the x component -m psidot v_y is zero
  // whatever its sign, and always has two stance feet, where dividing by the
  // foot COUNT instead of the stance count is invisible.
  const LocomotionHeuristicConfig config;
  WrenchHeuristicContext context = leftSingleSupport(0.5);
  context.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 1.5);
  context.cmdRateYawBaseRtWorld = 0.8;
  // omega x v = (0, 0, 0.8) x (0, 1.5, 0) = (-1.2, 0, 0); times m = 40 over one
  // stance foot: (-48, 0, 0). The center of a left turn taken while moving +y
  // is at -x.
  const vector3_t offsetForceFootEwrtWorld =
      computeNamedOffsetForceFootEwrtWorld("centripetal_acceleration", config,
                                           context, kContactLeftIndex);
  EXPECT_NEAR(offsetForceFootEwrtWorld.x(), -48.0, 1.0e-9);
  EXPECT_NEAR(offsetForceFootEwrtWorld.y(), 0.0, 1.0e-12);
  EXPECT_NEAR(offsetForceFootEwrtWorld.z(), 0.0, 1.0e-12);

  // `scale` blends it: 0.5 * -48 = -24.
  LocomotionHeuristicConfig halved = config;
  halved.centripetalAccelerationParameters.scale = 0.5;
  EXPECT_NEAR(
      computeNamedOffsetForceFootEwrtWorld("centripetal_acceleration", halved,
                                           context, kContactLeftIndex)
          .x(),
      -24.0, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     CentripetalAbsoluteClampReplacesTheWeightRatio) {
  WrenchHeuristicContext context = leftSingleSupport(0.5);
  context.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(0.0, 1.5);
  context.cmdRateYawBaseRtWorld = 0.8;

  // maxForceComEwrtWorldXy 30 N clamps the 48 N demand.
  LocomotionHeuristicConfig absolute;
  absolute.centripetalAccelerationParameters.maxForceComEwrtWorldXy = 30.0;
  EXPECT_NEAR(
      computeNamedOffsetForceFootEwrtWorld("centripetal_acceleration", absolute,
                                           context, kContactLeftIndex)
          .x(),
      -30.0, 1.0e-9);

  // A demand of m psidot v = 40 * 2.5 * 1.5 = 150 N is between the ratio
  // clamp (0.3 W = 117.72 N) and a 200 N absolute clamp. With the absolute
  // clamp set, the ratio must play no part...
  WrenchHeuristicContext fast = context;
  fast.cmdRateYawBaseRtWorld = 2.5;
  LocomotionHeuristicConfig generous;
  generous.centripetalAccelerationParameters.maxForceComEwrtWorldXy = 200.0;
  EXPECT_NEAR(computeNamedOffsetForceFootEwrtWorld(
                  "centripetal_acceleration", generous, fast, kContactLeftIndex)
                  .x(),
              -150.0, 1.0e-9);
  // ...and with it at 0 the ratio is the clamp.
  const LocomotionHeuristicConfig ratio;
  EXPECT_NEAR(computeNamedOffsetForceFootEwrtWorld(
                  "centripetal_acceleration", ratio, fast, kContactLeftIndex)
                  .x(),
              -0.3 * kWeight, 1.0e-9);
}

TEST(
    LocomotionHeuristicFormulas,
    CentripetalClampIsTheSameShareOfEachFootsFrictionBudgetInSingleAndDoubleSupport) {
  // The property the clamp exists for. Each stance foot carries W / n of the
  // weight, so its friction budget is mu W / n. A clamp on the TOTAL force,
  // shared like the weight, leaves every foot the same fraction of its own
  // budget whatever n is; a clamp on each foot's share would allow twice the
  // fraction in double support. Evaluated on a demand far past the clamp, at
  // several clamps and turn directions, against that ratio rather than a
  // number.
  const scalar_t mu = 0.5;
  for (const scalar_t ratioOfWeight : {0.05, 0.2, 0.3}) {
    for (const scalar_t cmdRateYawBaseRtWorld : {-3.0, 2.0}) {
      LocomotionHeuristicConfig config;
      config.centripetalAccelerationParameters.maxForceComEwrtWorldXy = 0.0;
      config.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy =
          ratioOfWeight;
      WrenchHeuristicContext single = leftSingleSupport(0.5);
      single.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(4.0, -3.0);
      single.cmdRateYawBaseRtWorld = cmdRateYawBaseRtWorld;
      WrenchHeuristicContext both = doubleSupport(0.5, 0.5);
      both.cmdLinvelBaseRtWorldEwrtWorldXy =
          single.cmdLinvelBaseRtWorldEwrtWorldXy;
      both.cmdRateYawBaseRtWorld = cmdRateYawBaseRtWorld;
      ASSERT_GT(kMass * std::abs(cmdRateYawBaseRtWorld) *
                    single.cmdLinvelBaseRtWorldEwrtWorldXy.norm(),
                2.0 * ratioOfWeight * kWeight)
          << "the demand must bind";

      const scalar_t singleShare =
          computeNamedOffsetForceFootEwrtWorld(
              "centripetal_acceleration", config, single, kContactLeftIndex)
              .norm() /
          (mu * kWeight / 1.0);
      const scalar_t doubleShare =
          computeNamedOffsetForceFootEwrtWorld("centripetal_acceleration",
                                               config, both, kContactLeftIndex)
              .norm() /
          (mu * kWeight / 2.0);
      EXPECT_NEAR(singleShare, ratioOfWeight / mu, 1.0e-12)
          << "ratio " << ratioOfWeight << ", yaw rate "
          << cmdRateYawBaseRtWorld;
      EXPECT_NEAR(doubleShare, ratioOfWeight / mu, 1.0e-12)
          << "ratio " << ratioOfWeight << ", yaw rate "
          << cmdRateYawBaseRtWorld;
      // The two feet of double support carry the same share, and together
      // exactly the clamped total.
      const vector3_t offsetForceLfootEwrtWorld =
          computeNamedOffsetForceFootEwrtWorld("centripetal_acceleration",
                                               config, both, kContactLeftIndex);
      const vector3_t offsetForceRfootEwrtWorld =
          computeNamedOffsetForceFootEwrtWorld(
              "centripetal_acceleration", config, both, kContactRightIndex);
      EXPECT_LT((offsetForceLfootEwrtWorld - offsetForceRfootEwrtWorld).norm(),
                1.0e-12);
      EXPECT_NEAR(
          (offsetForceLfootEwrtWorld + offsetForceRfootEwrtWorld).norm(),
          ratioOfWeight * kWeight, 1.0e-9);
      // The direction survives the clamp: still m omega x v, towards the center
      // of the turn.
      const vector3_t unclamped(-kMass * cmdRateYawBaseRtWorld *
                                    both.cmdLinvelBaseRtWorldEwrtWorldXy.y(),
                                kMass * cmdRateYawBaseRtWorld *
                                    both.cmdLinvelBaseRtWorldEwrtWorldXy.x(),
                                0.0);
      EXPECT_NEAR(
          offsetForceLfootEwrtWorld.normalized().dot(unclamped.normalized()),
          1.0, 1.0e-12);
    }
  }
}

TEST(LocomotionHeuristicFormulas,
     ImpulseScalingMeetsTheImpulseBudgetOverACycleOfItsDutyFactor) {
  // The property the heuristic exists for, evaluated THROUGH THE CODE: over a
  // cycle of duty factor beta the mean number of feet down is 2 beta, and the
  // mean total vertical reference must come back to exactly W. A gait of beta =
  // 0.6 is 20 % double support and 80 % single support.
  LocomotionHeuristicConfig config;
  config.formulation.wrenchHeuristics = {"impulse_scaling"};
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(config, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();

  const scalar_t doubleSupportOffsetForceLfootEwrtWorldZ =
      (*layer)
          ->computeOffsetForceFootEwrtWorld(doubleSupport(0.6, 0.6),
                                            kContactLeftIndex)
          .z();
  const scalar_t singleSupportOffsetForceLfootEwrtWorldZ =
      (*layer)
          ->computeOffsetForceFootEwrtWorld(leftSingleSupport(0.6),
                                            kContactLeftIndex)
          .z();
  // Both feet are asked for W / (2 * 0.6) = 327 N whatever the stance count:
  // +130.8 on W/2, -65.4 on W.
  EXPECT_NEAR(doubleSupportOffsetForceLfootEwrtWorldZ, 130.8, 1.0e-9);
  EXPECT_NEAR(singleSupportOffsetForceLfootEwrtWorldZ, -65.4, 1.0e-9);
  const scalar_t meanTotal =
      0.2 * 2.0 * (kWeight / 2.0 + doubleSupportOffsetForceLfootEwrtWorldZ) +
      0.8 * (kWeight + singleSupportOffsetForceLfootEwrtWorldZ);
  // The rejected form, (W / n) / beta, gives 654 N here: it would regularize
  // the CoM towards accelerating upwards.
  EXPECT_NEAR(meanTotal, kWeight, 1.0e-9)
      << "the cycle-averaged vertical reference must equal the robot's weight";

  // `scale` blends linearly between weight compensation and Bledt's value: half
  // of 130.8.
  LocomotionHeuristicConfig halved;
  halved.impulseScaling.scale = 0.5;
  EXPECT_NEAR(
      computeNamedOffsetForceFootEwrtWorld(
          "impulse_scaling", halved, doubleSupport(0.6, 0.6), kContactLeftIndex)
          .z(),
      65.4, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     ImpulseScalingFloorsTheDutyFactorBeforeTakingTheReciprocal) {
  // With the force-ratio clamp opened to 10, the duty-factor floor is the only
  // thing standing between 1/beta and an unbounded reference. beta 0.1 floored
  // to 0.4: W / (2 * 0.4) - W / 2 = 490.5 - 196.2 = 294.3 N. Without the floor
  // it would be W / 0.2 - W / 2 = 1765.8 N - and with the default ratio of 2
  // both would clamp to the same 196.2, which is why the older test could not
  // tell.
  LocomotionHeuristicConfig config;
  config.impulseScaling.maximumWeightCompensationRatio = 10.0;
  config.impulseScaling.minimumDutyFactor = 0.4;
  EXPECT_NEAR(
      computeNamedOffsetForceFootEwrtWorld(
          "impulse_scaling", config, doubleSupport(0.1, 0.1), kContactLeftIndex)
          .z(),
      294.3, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas, ImpulseScalingNeverAsksAFootToPullDown) {
  // scale 3 is admissible (only a negative one is rejected). In single support
  // at beta 0.9 the blend is W + 3 * (W / 1.8 - W) = 392.4 - 523.2 = -130.8 N:
  // a foot pulling the robot through the floor. The lower clamp at zero turns
  // that into "no force", an offset of -W; without it the offset would be
  // -523.2.
  LocomotionHeuristicConfig config;
  config.impulseScaling.scale = 3.0;
  const vector3_t offsetForceFootEwrtWorld =
      computeNamedOffsetForceFootEwrtWorld(
          "impulse_scaling", config, leftSingleSupport(0.9), kContactLeftIndex);
  EXPECT_NEAR(offsetForceFootEwrtWorld.z(), -kWeight, 1.0e-9);
  EXPECT_NEAR(kWeight + offsetForceFootEwrtWorld.z(), 0.0, 1.0e-9)
      << "the reference itself is clamped to zero, not below";
}

TEST(LocomotionHeuristicFormulas, ImpulseScalingReadsEachFootsOwnDutyFactor) {
  // Every older case has both feet at the same beta and queries only the left
  // foot, so reading stanceDutyFactor[0] for every foot passes. Here: left W
  // / 1.4 - W / 2 = 84.0857 N, right W / 1.1 - W / 2 = 160.5273 N.
  const LocomotionHeuristicConfig config;
  const WrenchHeuristicContext context = doubleSupport(0.7, 0.55);
  EXPECT_NEAR(computeNamedOffsetForceFootEwrtWorld("impulse_scaling", config,
                                                   context, kContactLeftIndex)
                  .z(),
              84.08571428571432, 1.0e-9);
  EXPECT_NEAR(computeNamedOffsetForceFootEwrtWorld("impulse_scaling", config,
                                                   context, kContactRightIndex)
                  .z(),
              160.52727272727273, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     ImpulseScalingDescribesTheFormulaItImplements) {
  // The banner used to print `f_z *= s/beta + 1-s`, the instantaneous form the
  // implementation explicitly rejects because it puts W/beta on the ground at
  // every instant. The operator reads this line to know what is running.
  absl::StatusOr<std::unique_ptr<WrenchHeuristic>> heuristic =
      LocomotionHeuristicFactory::makeWrenchHeuristic("impulse_scaling");
  ASSERT_TRUE(heuristic.ok()) << heuristic.status().message();
  LocomotionHeuristicConfig config;
  config.impulseScaling.scale = 0.75;
  config.impulseScaling.minimumDutyFactor = 0.3;
  config.impulseScaling.maximumWeightCompensationRatio = 1.5;
  ASSERT_TRUE((*heuristic)->configure(config, testModel()).ok());

  const std::string description = (*heuristic)->describe();
  EXPECT_TRUE(absl::StrContains(
      description, "f_z = W/n + 0.75 * (W/(F max(beta, 0.3)) - W/n)"))
      << description;
  EXPECT_TRUE(absl::StrContains(description, "[0, 1.5 * W/n]")) << description;
  EXPECT_FALSE(absl::StrContains(description, "*=")) << description;
  EXPECT_FALSE(absl::StrContains(description, "s/beta")) << description;
}

TEST(LocomotionHeuristicFormulas, SteppingDescriptionsNameTheStanceTerm) {
  // The stance terms are the part of these two formulas that is not Bledt's,
  // and a banner that omitted them would show an operator the constant gain
  // while the controller runs a larger one. translational_stepping has one per
  // axis, set to different values, so that a banner dropping the lateral one,
  // or printing the forward fraction in its place, fails as well.
  LocomotionHeuristicConfig config;
  config.translationalStepping.forwardStanceFraction = 0.375;
  config.translationalStepping.lateralStanceFraction = 0.4375;
  config.inPlaceTurning.forwardStanceLever = 0.0625;
  for (const std::pair<const char* absl_nonnull, const char* absl_nonnull>&
           entry :
       {std::pair<const char* absl_nonnull, const char* absl_nonnull>{
            "translational_stepping", "0.375 * T_stance"},
        std::pair<const char* absl_nonnull, const char* absl_nonnull>{
            "translational_stepping", "0.4375 * T_stance"},
        std::pair<const char* absl_nonnull, const char* absl_nonnull>{
            "in_place_turning", "0.0625 * T_stance"}}) {
    absl::StatusOr<std::unique_ptr<FootholdHeuristic>> heuristic =
        LocomotionHeuristicFactory::makeFootholdHeuristic(entry.first);
    ASSERT_TRUE(heuristic.ok()) << heuristic.status().message();
    ASSERT_TRUE((*heuristic)->configure(config, testModel()).ok());
    EXPECT_TRUE(absl::StrContains((*heuristic)->describe(), entry.second))
        << (*heuristic)->describe();
  }
}

/*=============================================== base-pose formulae (H42)
 * ==============================================*/

TEST(LocomotionHeuristicFormulas,
     PeriodicOrientationRatesAreTheTimeDerivativesOfItsOffsets) {
  // Along a node trajectory the phase advances at gaitPhaseRate, so d(roll)/dt
  // is the central difference of the roll over a step of the phase, times that
  // rate (for both channels, at several phases, rates and coefficients), and
  // it vanishes where the phase is frozen. Every other base-pose heuristic is a
  // function of the command alone and leaves the rates at 0.
  LocomotionHeuristicConfig config;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldRoll = 0.03;
  config.periodicOrientationParameters.rollPhaseRate = 2.0 * std::numbers::pi;
  config.periodicOrientationParameters.rollPhaseOffset = 0.4;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldPitch =
      -0.02;
  config.periodicOrientationParameters.pitchPhaseRate = 4.0 * std::numbers::pi;
  config.periodicOrientationParameters.pitchPhaseOffset = -1.1;
  const scalar_t step = 1.0e-7;
  for (const scalar_t phase : {0.0, 0.13, 0.37, 0.5, 0.81}) {
    for (const scalar_t phaseRate : {0.0, 0.625, 1.25}) {
      BasePoseHeuristicContext context;
      context.gaitPhase = phase;
      context.gaitPhaseRate = phaseRate;
      const BasePoseOffset offset =
          basePoseHeuristicOffsetOf("periodic_orientation", config, context);
      BasePoseHeuristicContext ahead = context;
      ahead.gaitPhase = phase + step;
      BasePoseHeuristicContext behind = context;
      behind.gaitPhase = phase - step;
      const BasePoseOffset aheadOffset =
          basePoseHeuristicOffsetOf("periodic_orientation", config, ahead);
      const BasePoseOffset behindOffset =
          basePoseHeuristicOffsetOf("periodic_orientation", config, behind);
      EXPECT_NEAR(offset.offsetRateEulerzyxBaseRtWorldRoll,
                  (aheadOffset.offsetEulerzyxBaseRtWorldRoll -
                   behindOffset.offsetEulerzyxBaseRtWorldRoll) /
                      (2.0 * step) * phaseRate,
                  1.0e-7)
          << "phase " << phase << ", rate " << phaseRate;
      EXPECT_NEAR(offset.offsetRateEulerzyxBaseRtWorldPitch,
                  (aheadOffset.offsetEulerzyxBaseRtWorldPitch -
                   behindOffset.offsetEulerzyxBaseRtWorldPitch) /
                      (2.0 * step) * phaseRate,
                  1.0e-7)
          << "phase " << phase << ", rate " << phaseRate;
    }
  }
  BasePoseHeuristicContext moving;
  moving.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(1.1, -0.4);
  moving.gaitPhase = 0.3;
  moving.gaitPhaseRate = 1.25;
  LocomotionHeuristicConfig commandOnly;
  commandOnly.orientationCompensationParameters.pitchPerForwardVelocityGain =
      0.05;
  commandOnly.orientationCompensationParameters.rollPerLateralVelocityGain =
      0.02;
  commandOnly.heightCompensation.heightPerSpeedGain = -0.03;
  for (const char* absl_nonnull name :
       {"orientation_compensation", "height_compensation"}) {
    const BasePoseOffset offset =
        basePoseHeuristicOffsetOf(name, commandOnly, moving);
    EXPECT_EQ(offset.offsetRateEulerzyxBaseRtWorldRoll, 0.0) << name;
    EXPECT_EQ(offset.offsetRateEulerzyxBaseRtWorldPitch, 0.0) << name;
  }
}

TEST(LocomotionHeuristicFormulas,
     HeightCompensationIsAQuadraticInTheSpeedMagnitude) {
  // At |v| = 1 along x, v, v^2 and |v_x| are all the same number; at v = (1.2,
  // 0.9) they are 1.5, 2.25 and 1.2.
  LocomotionHeuristicConfig config;
  config.heightCompensation.heightPerSpeedSquaredGain = -0.01;
  config.heightCompensation.heightPerSpeedGain = -0.02;
  config.heightCompensation.offsetPosBaseRtWorldEwrtWorldZ = 0.005;
  config.heightCompensation.maxOffsetPosBaseRtWorldEwrtWorldZ = 0.05;

  BasePoseHeuristicContext context;
  context.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(1.2, 0.9);
  // -0.01 * 2.25 - 0.02 * 1.5 + 0.005 = -0.0475; linear-in-a2 gives -0.04,
  // |v_x| gives -0.0334.
  const BasePoseOffset offset =
      basePoseHeuristicOffsetOf("height_compensation", config, context);
  EXPECT_NEAR(offset.offsetPosBaseRtWorldEwrtWorldZ, -0.0475, 1.0e-12);
  EXPECT_NEAR(offset.offsetEulerzyxBaseRtWorldRoll, 0.0, kTol);
  EXPECT_NEAR(offset.offsetEulerzyxBaseRtWorldPitch, 0.0, kTol);

  // The POSITIVE side of the clamp: 0.2 - 0.0525 = 0.1475 -> 0.05.
  LocomotionHeuristicConfig rising = config;
  rising.heightCompensation.offsetPosBaseRtWorldEwrtWorldZ = 0.2;
  EXPECT_NEAR(basePoseHeuristicOffsetOf("height_compensation", rising, context)
                  .offsetPosBaseRtWorldEwrtWorldZ,
              0.05, 1.0e-12);
}

TEST(LocomotionHeuristicFormulas,
     OrientationCompensationClampsPitchAsWellAsRoll) {
  // The older test saturates only roll, so deleting the pitch clamp passes it.
  LocomotionHeuristicConfig config;
  config.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.0725;
  config.orientationCompensationParameters.offsetEulerzyxBaseRtWorldRoll = 0.01;
  config.orientationCompensationParameters.maxOffsetEulerzyxBaseRtWorld = 0.1;

  BasePoseHeuristicContext forward;
  forward.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(100.0, 0.0);
  const BasePoseOffset leaning =
      basePoseHeuristicOffsetOf("orientation_compensation", config, forward);
  EXPECT_NEAR(leaning.offsetEulerzyxBaseRtWorldPitch, 0.1, 1.0e-12);
  EXPECT_NEAR(leaning.offsetEulerzyxBaseRtWorldRoll, 0.01, 1.0e-12)
      << "roll follows the lateral command only";

  BasePoseHeuristicContext backward;
  backward.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(-100.0, 0.0);
  EXPECT_NEAR(
      basePoseHeuristicOffsetOf("orientation_compensation", config, backward)
          .offsetEulerzyxBaseRtWorldPitch,
      -0.1, 1.0e-12);
}

TEST(LocomotionHeuristicFormulas,
     PeriodicOrientationRollRunsAtItsOwnRateAndPhase) {
  // The shipped Atlas block uses the ROLL channel (pelvic obliquity at stride
  // frequency); the older test sets only pitch. Roll at 2 pi per cycle and
  // pitch at 4 pi per cycle, so a roll computed with the pitch rate vanishes at
  // phase 0.25 instead of peaking.
  LocomotionHeuristicConfig config;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldRoll = 0.03;
  config.periodicOrientationParameters.rollPhaseRate = 2.0 * std::numbers::pi;
  config.periodicOrientationParameters.rollPhaseOffset = 0.0;
  config.periodicOrientationParameters.amplitudeEulerzyxBaseRtWorldPitch = 0.02;
  config.periodicOrientationParameters.pitchPhaseRate = 4.0 * std::numbers::pi;

  BasePoseHeuristicContext context;
  context.gaitPhase =
      0.25;  // roll 0.03 sin(pi/2) = 0.03, pitch 0.02 sin(pi) = 0
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetEulerzyxBaseRtWorldRoll,
              0.03, 1.0e-12);
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetEulerzyxBaseRtWorldPitch,
              0.0, 1.0e-12);
  context.gaitPhase = 0.75;  // roll 0.03 sin(3 pi/2) = -0.03
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetEulerzyxBaseRtWorldRoll,
              -0.03, 1.0e-12);
  context.gaitPhase =
      0.125;  // roll 0.03 sin(pi/4), pitch 0.02 sin(pi/2) = 0.02
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetEulerzyxBaseRtWorldRoll,
              0.03 * std::sqrt(0.5), 1.0e-12);
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetEulerzyxBaseRtWorldPitch,
              0.02, 1.0e-12);
  EXPECT_NEAR(basePoseHeuristicOffsetOf("periodic_orientation", config, context)
                  .offsetPosBaseRtWorldEwrtWorldZ,
              0.0, kTol);

  // The roll phase offset is its own: pi/2 at phase 0 is a peak.
  LocomotionHeuristicConfig shifted = config;
  shifted.periodicOrientationParameters.rollPhaseOffset =
      std::numbers::pi / 2.0;
  context.gaitPhase = 0.0;
  EXPECT_NEAR(
      basePoseHeuristicOffsetOf("periodic_orientation", shifted, context)
          .offsetEulerzyxBaseRtWorldRoll,
      0.03, 1.0e-12);
  EXPECT_NEAR(
      basePoseHeuristicOffsetOf("periodic_orientation", shifted, context)
          .offsetEulerzyxBaseRtWorldPitch,
      0.0, 1.0e-12);
}

/*========================================== Create(): refusals and warnings
 * ==========================================*/

TEST(LocomotionHeuristicFormulas,
     CreateRefusesAFootholdListThatNothingKeepsApart) {
  // With the step width at zero and no hip_centered_stepping, every other
  // foothold heuristic corrects a target on the base's own lateral line: both
  // feet are aimed at the same point. SA01, G1 and R1 ship
  // nom_pos_lfoot_rt_rfoot_ewrt_heading_y 0.
  LocomotionHeuristicConfig config;
  config.formulation.footholdHeuristics = {"capture_point",
                                           "translational_stepping"};
  for (const scalar_t nomPosLfootRtRfootEwrtHeadingY :
       {0.0, -0.1, std::numeric_limits<scalar_t>::quiet_NaN()}) {
    LocomotionHeuristicEnvironment environment;
    environment.nomPosLfootRtRfootEwrtHeadingY = nomPosLfootRtRfootEwrtHeadingY;
    const absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
        LocomotionHeuristicLayer::Create(config, testModel(), environment);
    ASSERT_FALSE(layer.ok())
        << "nomPosLfootRtRfootEwrtHeadingY " << nomPosLfootRtRfootEwrtHeadingY;
    EXPECT_EQ(layer.status().code(), absl::StatusCode::kInvalidArgument);
    const std::string message(layer.status().message());
    EXPECT_TRUE(absl::StrContains(
        message, "nominal_foothold.nom_pos_lfoot_rt_rfoot_ewrt_heading_y"))
        << message;
    EXPECT_TRUE(absl::StrContains(message, "hip_centered_stepping")) << message;
  }
}

TEST(LocomotionHeuristicFormulas,
     CreateAcceptsAFootholdListKeptApartByTheHipsOrByTheStepWidth) {
  LocomotionHeuristicEnvironment zeroWidth;
  zeroWidth.nomPosLfootRtRfootEwrtHeadingY = 0.0;

  // The hips keep the feet apart.
  LocomotionHeuristicConfig anchored;
  anchored.formulation.footholdHeuristics = {"capture_point",
                                             "hip_centered_stepping"};
  const absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> withHips =
      LocomotionHeuristicLayer::Create(anchored, testModel(), zeroWidth);
  EXPECT_TRUE(withHips.ok()) << withHips.status().message();

  // The step width keeps the feet apart.
  LocomotionHeuristicConfig unanchored;
  unanchored.formulation.footholdHeuristics = {"capture_point"};
  const absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> withWidth =
      LocomotionHeuristicLayer::Create(unanchored, testModel(),
                                       steppingEnvironment());
  EXPECT_TRUE(withWidth.ok()) << withWidth.status().message();

  // The check is about the FOOTHOLD channel: the other two do not place feet
  // and load at any step width.
  LocomotionHeuristicConfig noFoothold;
  noFoothold.formulation.basePoseHeuristics = {"orientation_compensation"};
  noFoothold.formulation.wrenchHeuristics = {"impulse_scaling"};
  const absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>>
      otherChannels =
          LocomotionHeuristicLayer::Create(noFoothold, testModel(), zeroWidth);
  EXPECT_TRUE(otherChannels.ok()) << otherChannels.status().message();
}

TEST(LocomotionHeuristicFormulas,
     CreateWarnsThatBasePoseHeuristicsDoNothingUnderAcomTracking) {
  // The cost factory zeroes Q's base-pose block under ACoM tracking, so the
  // shaped reference reaches no cost.
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation",
                                           "height_compensation"};
  LocomotionHeuristicEnvironment environment = steppingEnvironment();
  environment.listsComAndAcomTrackingCost = true;

  WarningLog log;
  ASSERT_TRUE(
      LocomotionHeuristicLayer::Create(config, testModel(), environment).ok());
  EXPECT_EQ(log.count("com_and_acom_tracking_cost"), 1u) << log.all();
  EXPECT_EQ(log.count("locomotion_heuristics.base_pose_heuristics lists "
                      "orientation_compensation, height_compensation"),
            1u)
      << log.all();
}

TEST(LocomotionHeuristicFormulas,
     CreateWarnsThatFootholdHeuristicsDoNothingWithTheFootPositionUntracked) {
  LocomotionHeuristicConfig config;
  config.formulation.footholdHeuristics = {"hip_centered_stepping",
                                           "translational_stepping"};
  LocomotionHeuristicEnvironment environment = steppingEnvironment();
  environment.footholdIsUntracked = true;

  WarningLog log;
  ASSERT_TRUE(
      LocomotionHeuristicLayer::Create(config, testModel(), environment).ok());
  EXPECT_EQ(log.count("task_space_foot_cost.weights.pos_x"), 1u) << log.all();
  EXPECT_EQ(log.count("locomotion_heuristics.foothold_heuristics lists "
                      "hip_centered_stepping, translational_stepping"),
            1u)
      << log.all();
}

TEST(
    LocomotionHeuristicFormulas,
    CreateWarnsAboutTheForwardKinematicsCostOfAHorizontalForceUnderBasisVectors) {
  LocomotionHeuristicEnvironment environment = steppingEnvironment();
  environment.usesContactBasisVectorInputs = true;

  LocomotionHeuristicConfig horizontal;
  horizontal.formulation.wrenchHeuristics = {"impulse_scaling",
                                             "centripetal_acceleration"};
  {
    WarningLog log;
    ASSERT_TRUE(
        LocomotionHeuristicLayer::Create(horizontal, testModel(), environment)
            .ok());
    EXPECT_EQ(log.count("contact_input_parameterization is \"basis_vectors\""),
              1u)
        << log.all();
  }

  // A vertical-only wrench list never takes the forward-kinematics path, so
  // there is nothing to warn about.
  LocomotionHeuristicConfig vertical;
  vertical.formulation.wrenchHeuristics = {"impulse_scaling"};
  {
    WarningLog log;
    ASSERT_TRUE(
        LocomotionHeuristicLayer::Create(vertical, testModel(), environment)
            .ok());
    EXPECT_EQ(log.count("contact_input_parameterization is \"basis_vectors\""),
              0u)
        << log.all();
  }
}

TEST(LocomotionHeuristicFormulas,
     CreateIsSilentWhenEveryListedHeuristicCanAct) {
  // The warnings above are only useful if they are specific: one that fired on
  // every configuration would be noise the operator learns to ignore. The same
  // lists as above, in an environment where each channel reaches a cost.
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation",
                                           "height_compensation"};
  config.formulation.footholdHeuristics = {"hip_centered_stepping",
                                           "translational_stepping"};
  config.formulation.wrenchHeuristics = {"impulse_scaling",
                                         "centripetal_acceleration"};
  {
    WarningLog log;
    ASSERT_TRUE(LocomotionHeuristicLayer::Create(config, testModel(),
                                                 steppingEnvironment())
                    .ok());
    EXPECT_TRUE(log.warnings().empty()) << log.all();
  }

  // And an environment that WOULD make a channel inert is not warned about when
  // that channel lists nothing.
  LocomotionHeuristicEnvironment hostile = steppingEnvironment();
  hostile.listsComAndAcomTrackingCost = true;
  hostile.footholdIsUntracked = true;
  hostile.usesContactBasisVectorInputs = true;
  const LocomotionHeuristicConfig empty;
  {
    WarningLog log;
    ASSERT_TRUE(
        LocomotionHeuristicLayer::Create(empty, testModel(), hostile).ok());
    EXPECT_TRUE(log.warnings().empty()) << log.all();
  }

  // Positive control: the listed configuration in that environment does warn,
  // once per inert channel.
  {
    WarningLog log;
    ASSERT_TRUE(
        LocomotionHeuristicLayer::Create(config, testModel(), hostile).ok());
    EXPECT_EQ(log.count("com_and_acom_tracking_cost"), 1u) << log.all();
    EXPECT_EQ(log.count("task_space_foot_cost.weights.pos_x"), 1u) << log.all();
    EXPECT_EQ(log.count("contact_input_parameterization is \"basis_vectors\""),
              1u)
        << log.all();
  }
}

TEST(LocomotionHeuristicFormulas, CreateLogsTheFormulationWarnings) {
  LocomotionHeuristicConfig withoutHip;
  withoutHip.formulation.footholdHeuristics = {"capture_point"};
  WarningLog log;
  ASSERT_TRUE(LocomotionHeuristicLayer::Create(withoutHip, testModel(),
                                               steppingEnvironment())
                  .ok());
  EXPECT_EQ(log.count("does not list 'hip_centered_stepping'"), 1u)
      << log.all();
}

/*===================================================== reconfigure (H44)
 * =====================================================*/

TEST(LocomotionHeuristicFormulas, ReconfigureAppliesAllOfAReloadOrNoneOfIt) {
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation"};
  config.formulation.footholdHeuristics = {"translational_stepping"};
  config.formulation.wrenchHeuristics = {"impulse_scaling"};
  config.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.05;
  config.translationalStepping.forwardPerForwardVelocityGain = 0.2;
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(config, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();

  BasePoseHeuristicContext basePoseHeuristicContext;
  basePoseHeuristicContext.cmdLinvelBaseRtWorldEwrtHeadingXy =
      vector2_t(1.0, 0.0);
  FootholdHeuristicContext foothold = leftFoot();
  foothold.cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t(1.0, 0.0);
  const WrenchHeuristicContext wrenchHeuristicContext = doubleSupport(0.6, 0.6);
  EXPECT_NEAR((*layer)
                  ->basePoseHeuristicOffset(basePoseHeuristicContext)
                  .offsetEulerzyxBaseRtWorldPitch,
              0.05, 1.0e-12);
  EXPECT_NEAR((*layer)->computeOffsetPosFootRtWorldEwrtWorldXy(foothold).x(),
              0.2, 1.0e-12);
  EXPECT_NEAR((*layer)
                  ->computeOffsetForceFootEwrtWorld(wrenchHeuristicContext,
                                                    kContactLeftIndex)
                  .z(),
              130.8, 1.0e-9);

  // A reload that changes a coefficient in EVERY channel and is invalid
  // elsewhere must change none of them. Copying the running values into the
  // invalid reload, as the older test did, cannot tell a rejected reload from a
  // half-applied one.
  LocomotionHeuristicConfig invalid = config;
  invalid.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.03;
  invalid.translationalStepping.forwardPerForwardVelocityGain = 0.3;
  invalid.impulseScaling.scale = 0.5;
  invalid.capturePoint.maxNormOffsetPosFootRtWorldEwrtWorldXy =
      0.0;  // invalid, and in a heuristic that is not even listed
  EXPECT_FALSE((*layer)->reconfigure(invalid).ok());
  EXPECT_NEAR((*layer)
                  ->basePoseHeuristicOffset(basePoseHeuristicContext)
                  .offsetEulerzyxBaseRtWorldPitch,
              0.05, 1.0e-12);
  EXPECT_NEAR((*layer)->computeOffsetPosFootRtWorldEwrtWorldXy(foothold).x(),
              0.2, 1.0e-12);
  EXPECT_NEAR((*layer)
                  ->computeOffsetForceFootEwrtWorld(wrenchHeuristicContext,
                                                    kContactLeftIndex)
                  .z(),
              130.8, 1.0e-9);

  // Positive control: the same reload made valid applies all three.
  LocomotionHeuristicConfig valid = invalid;
  valid.capturePoint.maxNormOffsetPosFootRtWorldEwrtWorldXy = 0.25;
  ASSERT_TRUE((*layer)->reconfigure(valid).ok());
  EXPECT_NEAR((*layer)
                  ->basePoseHeuristicOffset(basePoseHeuristicContext)
                  .offsetEulerzyxBaseRtWorldPitch,
              -0.03, 1.0e-12);
  EXPECT_NEAR((*layer)->computeOffsetPosFootRtWorldEwrtWorldXy(foothold).x(),
              0.3, 1.0e-12);
  EXPECT_NEAR((*layer)
                  ->computeOffsetForceFootEwrtWorld(wrenchHeuristicContext,
                                                    kContactLeftIndex)
                  .z(),
              65.4, 1.0e-9);
}

TEST(LocomotionHeuristicFormulas,
     ReconfigureIgnoresAListChangedOnDiskAndReportsEachEditOnce) {
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation"};
  config.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.05;
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(config, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();

  BasePoseHeuristicContext context;
  context.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(1.0, 0.0);
  FootholdHeuristicContext pushed = leftFoot();
  pushed.measProxyLinvelComRtWorldEwrtWorldXy = vector2_t(0.5, 0.0);

  WarningLog log;
  // An edit that adds height_compensation on disk, next to a retuned pitch. The
  // list is structural and is NOT picked up
  // - the height stays zero although the new offsetPosBaseRtWorldEwrtWorldZ is
  // 0.02 - while the coefficient of the running list IS.
  LocomotionHeuristicConfig edited = config;
  edited.formulation.basePoseHeuristics = {"orientation_compensation",
                                           "height_compensation"};
  edited.heightCompensation.offsetPosBaseRtWorldEwrtWorldZ = 0.02;
  edited.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.03;
  ASSERT_TRUE((*layer)->reconfigure(edited).ok());
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetPosBaseRtWorldEwrtWorldZ,
      0.0, kTol);
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      -0.03, 1.0e-12)
      << "the coefficient must still be applied";
  EXPECT_EQ(log.count("base_pose_heuristics list has changed on disk"), 1u)
      << log.all();

  // A slider drag re-reads the same file: the same edit is not reported again.
  edited.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.04;
  ASSERT_TRUE((*layer)->reconfigure(edited).ok());
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      -0.04, 1.0e-12);
  EXPECT_EQ(log.count("changed on disk"), 1u) << log.all();

  // A further, DIFFERENT edit is reported, identifying the list it touched, and
  // a foothold heuristic added on disk is not instantiated either
  // (capture_point would answer this push).
  LocomotionHeuristicConfig editedAgain = edited;
  editedAgain.formulation.footholdHeuristics = {"capture_point"};
  ASSERT_TRUE((*layer)->reconfigure(editedAgain).ok());
  EXPECT_EQ(log.count("foothold_heuristics list has changed on disk"), 1u)
      << log.all();
  EXPECT_TRUE((*layer)->footholdEmpty());
  EXPECT_TRUE(
      (*layer)->computeOffsetPosFootRtWorldEwrtWorldXy(pushed).isZero(kTol));

  // Reverting the file to the running lists is not a change at all.
  const size_t reported = log.count("changed on disk");
  LocomotionHeuristicConfig reverted = config;
  reverted.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.07;
  ASSERT_TRUE((*layer)->reconfigure(reverted).ok());
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      0.07, 1.0e-12);
  EXPECT_EQ(log.count("changed on disk"), reported) << log.all();

  // ...but it ends the edit it reverted: making that SAME edit again is news.
  // The operator re-adds the heuristics after a revert and hot-reloads; if the
  // layer still remembered having reported them before the revert, the reload
  // would be silent and the operator would believe they were running. It must
  // be the most recently reported edit (editedAgain) that is re-applied, since
  // re-applying an older one differs from what was last reported anyway.
  const size_t basePoseHeuristicsReported =
      log.count("base_pose_heuristics list has changed on disk");
  const size_t footholdReported =
      log.count("foothold_heuristics list has changed on disk");
  ASSERT_TRUE((*layer)->reconfigure(editedAgain).ok());
  EXPECT_EQ(log.count("base_pose_heuristics list has changed on disk"),
            basePoseHeuristicsReported + 1)
      << log.all();
  EXPECT_EQ(log.count("foothold_heuristics list has changed on disk"),
            footholdReported + 1)
      << log.all();
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      -0.04, 1.0e-12)
      << "the coefficient must still be applied";
  EXPECT_TRUE((*layer)->footholdEmpty()) << "and the list still must not be";
}

TEST(LocomotionHeuristicFormulas,
     ReconfigureReportsAnEditThatEmptiesEveryList) {
  // The layer remembers which on-disk lists it has already reported, so that a
  // slider drag does not repeat the warning. If that memory starts out as the
  // EMPTY formulation rather than the running one, an edit that comments out
  // every heuristic looks "already reported" from the first reload on, and the
  // operator who disabled the heuristics on disk is never told they are still
  // running.
  LocomotionHeuristicConfig config;
  config.formulation.basePoseHeuristics = {"orientation_compensation"};
  config.orientationCompensationParameters.pitchPerForwardVelocityGain = 0.05;
  absl::StatusOr<std::unique_ptr<LocomotionHeuristicLayer>> layer =
      LocomotionHeuristicLayer::Create(config, testModel(),
                                       steppingEnvironment());
  ASSERT_TRUE(layer.ok()) << layer.status().message();

  BasePoseHeuristicContext context;
  context.cmdLinvelBaseRtWorldEwrtHeadingXy = vector2_t(1.0, 0.0);
  ASSERT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      0.05, 1.0e-12);

  WarningLog log;
  LocomotionHeuristicConfig
      emptied;  // every list empty, as after commenting out every name
  emptied.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.03;
  ASSERT_TRUE((*layer)->reconfigure(emptied).ok());
  EXPECT_EQ(log.count("changed on disk"), 1u) << log.all();
  EXPECT_EQ(log.count("base_pose_heuristics list has changed on disk"), 1u)
      << log.all();
  // The running list is kept, and its coefficient follows the file: -0.03
  // * 1.0.
  EXPECT_FALSE((*layer)->empty());
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      -0.03, 1.0e-12);

  // Reported once: the same emptied file re-read by the next slider drag is not
  // reported again.
  emptied.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.02;
  ASSERT_TRUE((*layer)->reconfigure(emptied).ok());
  EXPECT_EQ(log.count("changed on disk"), 1u) << log.all();
  EXPECT_NEAR(
      (*layer)->basePoseHeuristicOffset(context).offsetEulerzyxBaseRtWorldPitch,
      -0.02, 1.0e-12);
}

/*======================================================= validation
 * =======================================================*/

namespace {

/** One way of putting one key out of its admissible range, and the key the
 * rejection has to name. */
struct OutOfRange {
  const char* absl_nonnull key;
  void (*absl_nonnull breakIt)(LocomotionHeuristicConfig&);
};

}  // namespace

TEST(LocomotionHeuristicFormulas, ValidateRejectsEveryOutOfRangeKeyByName) {
  // One case per branch of validate(), each asserting the message includes the
  // key the operator has to change.
  const std::vector<OutOfRange> cases{
      {"locomotion_heuristics.base_pose_heuristics",
       [](LocomotionHeuristicConfig& c) {
         c.formulation.basePoseHeuristics = {"no_such_heuristic"};
       }},
      {"locomotion_heuristics.foothold_heuristics",
       [](LocomotionHeuristicConfig& c) {
         c.formulation.footholdHeuristics = {"capture_point", "capture_point"};
       }},
      {"locomotion_heuristics.orientation_compensation_parameters.max_offset_"
       "eulerzyx_base_rt_world",
       [](LocomotionHeuristicConfig& c) {
         c.orientationCompensationParameters.maxOffsetEulerzyxBaseRtWorld = 0.0;
       }},
      {"locomotion_heuristics.orientation_compensation_parameters.max_offset_"
       "eulerzyx_base_rt_world",
       [](LocomotionHeuristicConfig& c) {
         c.orientationCompensationParameters.maxOffsetEulerzyxBaseRtWorld =
             -0.1;
       }},
      {"locomotion_heuristics.height_compensation.max_offset_pos_base_rt_world_"
       "ewrt_world_z",
       [](LocomotionHeuristicConfig& c) {
         c.heightCompensation.maxOffsetPosBaseRtWorldEwrtWorldZ = -0.01;
       }},
      {"locomotion_heuristics.capture_point.override_pos_com_rt_feetmean_ewrt_"
       "world_z",
       [](LocomotionHeuristicConfig& c) {
         c.capturePoint.overridePosComRtFeetmeanEwrtWorldZ = -0.5;
       }},
      {"locomotion_heuristics.capture_point.max_norm_offset_pos_foot_rt_world_"
       "ewrt_world_xy",
       [](LocomotionHeuristicConfig& c) {
         c.capturePoint.maxNormOffsetPosFootRtWorldEwrtWorldXy = 0.0;
       }},
      {"locomotion_heuristics.capture_point.gain",
       [](LocomotionHeuristicConfig& c) { c.capturePoint.gain = -1.0; }},
      {"locomotion_heuristics.hip_centered_stepping.lateral_scale",
       [](LocomotionHeuristicConfig& c) {
         c.hipCenteredStepping.lateralScale = -1.0;
       }},
      {"locomotion_heuristics.hip_centered_stepping.longitudinal_scale",
       [](LocomotionHeuristicConfig& c) {
         c.hipCenteredStepping.longitudinalScale = -1.0;
       }},
      {"locomotion_heuristics.impulse_scaling.scale",
       [](LocomotionHeuristicConfig& c) { c.impulseScaling.scale = -0.5; }},
      {"locomotion_heuristics.impulse_scaling.minimum_duty_factor",
       [](LocomotionHeuristicConfig& c) {
         c.impulseScaling.minimumDutyFactor = 0.0;
       }},
      {"locomotion_heuristics.impulse_scaling.minimum_duty_factor",
       [](LocomotionHeuristicConfig& c) {
         c.impulseScaling.minimumDutyFactor = 1.5;
       }},
      {"locomotion_heuristics.impulse_scaling.maximum_weight_compensation_"
       "ratio",
       [](LocomotionHeuristicConfig& c) {
         c.impulseScaling.maximumWeightCompensationRatio = 0.99;
       }},
      {"locomotion_heuristics.centripetal_acceleration_parameters.scale",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.scale = -0.5;
       }},
      {"locomotion_heuristics.centripetal_acceleration_parameters.max_force_"
       "com_ewrt_"
       "world_xy",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.maxForceComEwrtWorldXy = -10.0;
       }},
      {"locomotion_heuristics.centripetal_acceleration_parameters.max_wnorm_"
       "force_com_ewrt_world_xy",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy = -0.3;
       }},
      {"locomotion_heuristics.centripetal_acceleration_parameters",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.maxForceComEwrtWorldXy = 0.0;
         c.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy = 0.0;
       }},
  };

  // Positive control: every case starts from a configuration that validates.
  ASSERT_TRUE(LocomotionHeuristicConfig().validate().ok());
  for (const OutOfRange& entry : cases) {
    LocomotionHeuristicConfig config;
    entry.breakIt(config);
    const absl::Status status = config.validate();
    ASSERT_FALSE(status.ok()) << entry.key;
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << entry.key;
    EXPECT_TRUE(absl::StrContains(status.message(), entry.key))
        << "expected '" << entry.key << "' in: " << status.message();
  }
}

TEST(LocomotionHeuristicFormulas, ValidateAcceptsEachRangeBoundary) {
  // The boundaries each check is documented to allow. A `<=` where a `<`
  // belongs would refuse the legitimate no-op (a zero scale, a zero override
  // meaning "measured") or the extreme a robot may genuinely want (beta floor
  // 1).
  const std::vector<OutOfRange> boundaries{
      {"height_compensation.max_offset_pos_base_rt_world_ewrt_world_z = 0",
       [](LocomotionHeuristicConfig& c) {
         c.heightCompensation.maxOffsetPosBaseRtWorldEwrtWorldZ = 0.0;
       }},
      {"capture_point.override_pos_com_rt_feetmean_ewrt_world_z = 0",
       [](LocomotionHeuristicConfig& c) {
         c.capturePoint.overridePosComRtFeetmeanEwrtWorldZ = 0.0;
       }},
      {"capture_point.gain = 0",
       [](LocomotionHeuristicConfig& c) { c.capturePoint.gain = 0.0; }},
      {"hip_centered_stepping.lateral_scale = 0",
       [](LocomotionHeuristicConfig& c) {
         c.hipCenteredStepping.lateralScale = 0.0;
       }},
      {"hip_centered_stepping.longitudinal_scale = 0",
       [](LocomotionHeuristicConfig& c) {
         c.hipCenteredStepping.longitudinalScale = 0.0;
       }},
      {"impulse_scaling.scale = 0",
       [](LocomotionHeuristicConfig& c) { c.impulseScaling.scale = 0.0; }},
      {"impulse_scaling.minimum_duty_factor = 1",
       [](LocomotionHeuristicConfig& c) {
         c.impulseScaling.minimumDutyFactor = 1.0;
       }},
      {"impulse_scaling.maximum_weight_compensation_ratio = 1",
       [](LocomotionHeuristicConfig& c) {
         c.impulseScaling.maximumWeightCompensationRatio = 1.0;
       }},
      {"centripetal_acceleration_parameters.scale = 0",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.scale = 0.0;
       }},
      {"centripetal_acceleration_parameters.max_wnorm_force_com_ewrt_world_xy "
       "= 0 "
       "with "
       "max_force_com_ewrt_world_xy set",
       [](LocomotionHeuristicConfig& c) {
         c.centripetalAccelerationParameters.maxForceComEwrtWorldXy = 50.0;
         c.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy = 0.0;
       }},
      {"fitted coefficients of either sign",
       [](LocomotionHeuristicConfig& c) {
         c.orientationCompensationParameters.pitchPerForwardVelocityGain = -0.2;
         c.translationalStepping.forwardStanceFraction = -0.1;
         c.inPlaceTurning.forwardStanceLever = -0.1;
       }},
  };
  for (const OutOfRange& entry : boundaries) {
    LocomotionHeuristicConfig config;
    entry.breakIt(config);
    const absl::Status status = config.validate();
    EXPECT_TRUE(status.ok()) << entry.key << ": " << status.message();
  }
}

TEST(LocomotionHeuristicFormulas,
     ValidateRejectsANotANumberInEveryRangeCheckedKey) {
  // A NaN fails every comparison, so a check written `value <= 0` or `value <
  // 0` lets it through and the heuristic then writes NaN into the reference at
  // every node. Each range-checked key is set to NaN on its own, from a
  // configuration that validates, and must be refused by name.
  const scalar_t nan = std::numeric_limits<scalar_t>::quiet_NaN();
  struct NotANumber {
    const char* absl_nonnull key;
    void (*absl_nonnull setNan)(LocomotionHeuristicConfig&, scalar_t);
  };
  const std::vector<NotANumber> cases{
      {"orientation_compensation_parameters.max_offset_eulerzyx_base_rt_world",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.orientationCompensationParameters.maxOffsetEulerzyxBaseRtWorld = v;
       }},
      {"height_compensation.max_offset_pos_base_rt_world_ewrt_world_z",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.heightCompensation.maxOffsetPosBaseRtWorldEwrtWorldZ = v;
       }},
      {"capture_point.override_pos_com_rt_feetmean_ewrt_world_z",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.capturePoint.overridePosComRtFeetmeanEwrtWorldZ = v;
       }},
      {"capture_point.max_norm_offset_pos_foot_rt_world_ewrt_world_xy",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.capturePoint.maxNormOffsetPosFootRtWorldEwrtWorldXy = v;
       }},
      {"capture_point.gain", [](LocomotionHeuristicConfig& c,
                                scalar_t v) { c.capturePoint.gain = v; }},
      {"hip_centered_stepping.lateral_scale",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.hipCenteredStepping.lateralScale = v;
       }},
      {"hip_centered_stepping.longitudinal_scale",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.hipCenteredStepping.longitudinalScale = v;
       }},
      {"impulse_scaling.scale", [](LocomotionHeuristicConfig& c,
                                   scalar_t v) { c.impulseScaling.scale = v; }},
      {"impulse_scaling.minimum_duty_factor",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.impulseScaling.minimumDutyFactor = v;
       }},
      {"impulse_scaling.maximum_weight_compensation_ratio",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.impulseScaling.maximumWeightCompensationRatio = v;
       }},
      {"centripetal_acceleration_parameters.scale",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.centripetalAccelerationParameters.scale = v;
       }},
      {"centripetal_acceleration_parameters.max_force_com_ewrt_world_xy",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.centripetalAccelerationParameters.maxForceComEwrtWorldXy = v;
       }},
      {"centripetal_acceleration_parameters.max_wnorm_force_com_ewrt_world_xy",
       [](LocomotionHeuristicConfig& c, scalar_t v) {
         c.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy = v;
       }},
  };
  ASSERT_TRUE(LocomotionHeuristicConfig().validate().ok());
  for (const NotANumber& entry : cases) {
    LocomotionHeuristicConfig config;
    entry.setNan(config, nan);
    const absl::Status status = config.validate();
    ASSERT_FALSE(status.ok()) << entry.key << " = NaN was accepted";
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << entry.key;
    EXPECT_TRUE(absl::StrContains(status.message(), entry.key))
        << "expected '" << entry.key << "' in: " << status.message();
  }
  // Both centripetal clamps NaN: neither is a positive clamp, so the pair is
  // refused too (the per-key check reports the first one; the point here is
  // that the pair cannot slip through as "a clamp is set").
  LocomotionHeuristicConfig both;
  both.centripetalAccelerationParameters.maxForceComEwrtWorldXy = nan;
  both.centripetalAccelerationParameters.maxWnormForceComEwrtWorldXy = nan;
  EXPECT_FALSE(both.validate().ok());
}

TEST(LocomotionHeuristicFormulas,
     rotateAboutVerticalTurnsHeadingComponentsIntoTheWorldAndBack) {
  const vector2_t planarVector(1.0, 2.0);
  const vector2_t quarterTurn =
      rotateAboutVertical(planarVector, std::numbers::pi / 2.0);
  EXPECT_NEAR(quarterTurn.x(), -2.0, kTol);
  EXPECT_NEAR(quarterTurn.y(), 1.0, kTol);
  const scalar_t yaw = 0.7;
  const vector2_t roundTrip =
      rotateAboutVertical(rotateAboutVertical(planarVector, yaw), -yaw);
  EXPECT_NEAR(roundTrip.x(), planarVector.x(), kTol);
  EXPECT_NEAR(roundTrip.y(), planarVector.y(), kTol);
}

}  // namespace ocs2::legged
