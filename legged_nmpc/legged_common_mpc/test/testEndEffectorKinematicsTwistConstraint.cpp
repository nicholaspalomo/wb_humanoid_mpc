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
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"
#include "ocs2_robotic_tools/common/RotationTransforms.h"
#include "ocs2_robotic_tools/end_effector/EndEffectorKinematics.h"

#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/constraint/EndEffectorKinematicsLinearVelConstraint.h"
#include "legged_common_mpc/constraint/EndEffectorKinematicsTwistConstraint.h"

/**
 * Tests of the stance-foot twist constraint, driven by an analytic stand-in for
 * the end-effector kinematics so that the constraint algebra can be checked
 * without a robot model.
 *
 * The property under test is that a 6D constraint actually pins all six degrees
 * of freedom of the foot. The orientation error with respect to a plane only
 * measures the tilt of the foot normal, so its rate spans two dimensions and,
 * used on its own, leaves the foot free to pivot about the contact normal.
 */
namespace ocs2::legged {
namespace {

constexpr size_t kStateDim = 6;  // [position(3), rotation vector(3)]
constexpr size_t kInputDim = 6;  // [linear velocity(3), angular velocity(3)]
constexpr scalar_t kTol = 1.0e-9;

matrix3_t rotationFromRotationVector(const vector3_t& rotvecEeRtWorld) {
  const scalar_t angle = rotvecEeRtWorld.norm();
  if (angle < 1.0e-12) return matrix3_t::Identity();
  return Eigen::AngleAxis<scalar_t>(angle, rotvecEeRtWorld / angle)
      .toRotationMatrix();
}

/**
 * End-effector kinematics whose pose is read straight out of the state and
 * whose twist is the input. The linear approximations are exact for the
 * position and the twist; the orientation-error approximation uses central
 * differences, which is enough for the tests that exercise it.
 */
class AnalyticEndEffectorKinematics final
    : public EndEffectorKinematics<scalar_t> {
 public:
  AnalyticEndEffectorKinematics() : ids_{"test_foot"} {}
  explicit AnalyticEndEffectorKinematics(std::vector<std::string> ids)
      : ids_(std::move(ids)) {}
  AnalyticEndEffectorKinematics* absl_nonnull clone() const override {
    return new AnalyticEndEffectorKinematics(*this);
  }
  const std::vector<std::string>& getIds() const override { return ids_; }

  static vector3_t getPosEeRtWorldEwrtWorld(const vector_t& state) {
    return state.head<3>();
  }
  static matrix3_t getRotmatEeRtWorld(const vector_t& state) {
    return rotationFromRotationVector(state.segment<3>(3));
  }

  std::vector<vector3_t> getPosEesRtWorldEwrtWorld(
      const vector_t& state) const override {
    return {getPosEeRtWorldEwrtWorld(state)};
  }
  std::vector<quaternion_t> getQuatEesRtWorld(
      const vector_t& state) const override {
    return {quaternion_t(getRotmatEeRtWorld(state))};
  }
  std::vector<vector3_t> getLinvelEesRtWorldEwrtWorld(
      const vector_t& /*state*/, const vector_t& input) const override {
    return {input.head<3>()};
  }
  std::vector<vector3_t> getAngvelEesRtWorldEwrtWorld(
      const vector_t& /*state*/, const vector_t& input) const override {
    return {input.tail<3>()};
  }
  std::vector<vector6_t> getTwistEesRtWorldEwrtWorld(
      const vector_t& /*state*/, const vector_t& input) const override {
    return {vector6_t(input)};
  }

  std::vector<vector3_t> getTiltEesRtSurfaceEwrtWorld(
      const vector_t& state,
      const std::vector<vector3_t>& normalSurfacesEwrtWorld) const override {
    return {rotationMatrixDistanceToPlane<scalar_t>(
        getRotmatEeRtWorld(state), normalSurfacesEwrtWorld.front())};
  }

  std::vector<VectorFunctionLinearApproximation>
  getLinearApproximationPosEesRtWorldEwrtWorld(
      const vector_t& state) const override {
    VectorFunctionLinearApproximation approx;
    approx.f = getPosEeRtWorldEwrtWorld(state);
    approx.dfdx = matrix_t::Zero(3, state.size());
    approx.dfdx.leftCols(3).setIdentity();
    return {approx};
  }

  std::vector<VectorFunctionLinearApproximation>
  getLinearApproximationTwistEesRtWorldEwrtWorld(
      const vector_t& state, const vector_t& input) const override {
    VectorFunctionLinearApproximation approx;
    approx.f = input;
    approx.dfdx = matrix_t::Zero(6, state.size());
    approx.dfdu = matrix_t::Identity(6, input.size());
    return {approx};
  }

  std::vector<VectorFunctionLinearApproximation>
  getLinearApproximationLinvelEesRtWorldEwrtWorld(
      const vector_t& state, const vector_t& input) const override {
    VectorFunctionLinearApproximation approx;
    approx.f = input.head<3>();
    approx.dfdx = matrix_t::Zero(3, state.size());
    approx.dfdu = matrix_t::Zero(3, input.size());
    approx.dfdu.leftCols(3).setIdentity();
    return {approx};
  }

  std::vector<VectorFunctionLinearApproximation>
  getLinearApproximationAngvelEesRtWorldEwrtWorld(
      const vector_t& state, const vector_t& input) const override {
    VectorFunctionLinearApproximation approx;
    approx.f = input.tail<3>();
    approx.dfdx = matrix_t::Zero(3, state.size());
    approx.dfdu = matrix_t::Zero(3, input.size());
    approx.dfdu.rightCols(3).setIdentity();
    return {approx};
  }

  std::vector<VectorFunctionLinearApproximation>
  getLinearApproximationTiltEesRtSurfaceEwrtWorld(
      const vector_t& state,
      const std::vector<vector3_t>& normalSurfacesEwrtWorld) const override {
    VectorFunctionLinearApproximation approx;
    approx.f =
        getTiltEesRtSurfaceEwrtWorld(state, normalSurfacesEwrtWorld).front();
    approx.dfdx = matrix_t::Zero(3, state.size());
    const scalar_t eps = 1.0e-6;
    for (Eigen::Index i = 0; i < state.size(); ++i) {
      vector_t plus = state;
      vector_t minus = state;
      plus(i) += eps;
      minus(i) -= eps;
      approx.dfdx.col(i) =
          (getTiltEesRtSurfaceEwrtWorld(plus, normalSurfacesEwrtWorld).front() -
           getTiltEesRtSurfaceEwrtWorld(minus, normalSurfacesEwrtWorld)
               .front()) /
          (2.0 * eps);
    }
    return {approx};
  }

 private:
  std::vector<std::string> ids_;
};

/** The gains the interface builds for a stance foot, with the defaults of
 * ModelSettings::FootConstraintConfig. */
EndEffectorKinematicsTwistConstraint::Config makeFootConfig(
    scalar_t positionGainZ = 1.0,
    scalar_t orientationGain = 0.1,
    scalar_t linearVelocityGain = 0.1,
    scalar_t angularVelocityGain = 0.01) {
  EndEffectorKinematicsTwistConstraint::Config config;
  config.b.setZero(6);
  config.Ax.setZero(6, 6);
  config.Av.setZero(6, 6);
  config.Ax(2, 2) = positionGainZ;
  config.Ax.block(3, 3, 3, 3) = matrix3_t::Identity() * orientationGain;
  config.Av(0, 0) = linearVelocityGain;
  config.Av(1, 1) = linearVelocityGain;
  config.Av(2, 2) = linearVelocityGain;
  config.Av(3, 3) = angularVelocityGain;
  config.Av(4, 4) = angularVelocityGain;
  config.Av(5, 5) = angularVelocityGain;
  return config;
}

vector_t makeState(const vector3_t& posEeRtWorldEwrtWorld,
                   const vector3_t& rotvecEeRtWorld) {
  vector_t state(kStateDim);
  state << posEeRtWorldEwrtWorld, rotvecEeRtWorld;
  return state;
}

vector_t makeInput(const vector3_t& linvelEeRtWorldEwrtWorld,
                   const vector3_t& angvelEeRtWorldEwrtWorld) {
  vector_t input(kInputDim);
  input << linvelEeRtWorldEwrtWorld, angvelEeRtWorldEwrtWorld;
  return input;
}

class TwistConstraintTest : public ::testing::Test {
 protected:
  AnalyticEndEffectorKinematics kinematics_;
};

// ==================== The yaw-rate row is opt-in ====================

TEST_F(TwistConstraintTest, YawRateRowIsInactiveByDefault) {
  // The default has to reproduce the behavior controllers were tuned against:
  // the plane-normal row of the orientation block stays empty, so a stance foot
  // may pivot about the contact normal without any residual.
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  EXPECT_FALSE(constraint.getConstrainYawRateAboutNormal());

  const vector_t state =
      makeState(vector3_t::Zero(), vector3_t(0.15, -0.2, 0.5));
  const vector3_t zAxisEeEwrtWorld =
      AnalyticEndEffectorKinematics::getRotmatEeRtWorld(state) *
      vector3_t::UnitZ();
  const vector_t atRest = constraint.getValue(
      /*time=*/0.0, state, makeInput(vector3_t::Zero(), vector3_t::Zero()),
      PreComputation());
  const vector_t spinning = constraint.getValue(
      /*time=*/0.0, state, makeInput(vector3_t::Zero(), 0.5 * zAxisEeEwrtWorld),
      PreComputation());
  EXPECT_TRUE((spinning - atRest).isZero(kTol))
      << "the default must not react to a spin about the contact normal";

  const VectorFunctionLinearApproximation approx =
      constraint.getLinearApproximation(
          /*time=*/0.0, state, makeInput(vector3_t::Zero(), vector3_t::Zero()),
          PreComputation());
  EXPECT_EQ(approx.dfdu.bottomRightCorner(3, 3).fullPivLu().rank(), 2)
      << "the orientation rows are rank two by default";
}

// ==================== The 6D constraint has to pin all six degrees of freedom
// ====================

TEST_F(TwistConstraintTest, YawRateAboutTheContactNormalIsConstrained) {
  // A foot spinning about its own normal keeps its position and its tilt, so
  // every term except the yaw rate is zero. Without the yaw-rate row the last
  // row of a 6D constraint is identically zero and the foot is free to pivot
  // while the constraint reports perfect satisfaction.
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  constraint.setConstrainYawRateAboutNormal(true);

  for (const vector3_t& rotvecEeRtWorld :
       {vector3_t(0.0, 0.0, 0.0), vector3_t(0.0, 0.0, 0.8),
        vector3_t(0.15, -0.2, 0.5)}) {
    const vector_t state = makeState(vector3_t::Zero(), rotvecEeRtWorld);
    const matrix3_t rotmatEeRtWorld =
        AnalyticEndEffectorKinematics::getRotmatEeRtWorld(state);
    const vector3_t zAxisEeEwrtWorld = rotmatEeRtWorld * vector3_t::UnitZ();

    const vector_t atRest = constraint.getValue(
        /*time=*/0.0, state, makeInput(vector3_t::Zero(), vector3_t::Zero()),
        PreComputation());
    const vector_t spinning = constraint.getValue(
        /*time=*/0.0, state,
        makeInput(vector3_t::Zero(), 0.5 * zAxisEeEwrtWorld), PreComputation());

    EXPECT_GT((spinning - atRest).norm(), 1.0e-4)
        << "spinning about the contact normal must violate the constraint";
    EXPECT_NEAR(spinning(5) - atRest(5), 0.01 * 0.5 * 0.5, 1.0e-9)
        << "the yaw row should be the angular velocity gain times half the "
           "rate about the contact normal";
  }
}

TEST_F(TwistConstraintTest, AngularBlockOfTheJacobianHasFullRank) {
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  constraint.setConstrainYawRateAboutNormal(true);
  for (const vector3_t& rotvecEeRtWorld :
       {vector3_t(0.0, 0.0, 0.0), vector3_t(0.3, 0.1, -0.7),
        vector3_t(-0.4, 0.25, 1.2)}) {
    const vector_t state =
        makeState(vector3_t(0.1, -0.2, 0.0), rotvecEeRtWorld);
    const VectorFunctionLinearApproximation approx =
        constraint.getLinearApproximation(
            /*time=*/0.0, state,
            makeInput(vector3_t::Zero(), vector3_t::Zero()), PreComputation());
    const matrix_t angularBlock = approx.dfdu.bottomRightCorner(3, 3);
    EXPECT_EQ(angularBlock.fullPivLu().rank(), 3)
        << "the orientation rows leave a rotation unconstrained:\n"
        << angularBlock;
    EXPECT_EQ(approx.dfdu.fullPivLu().rank(), 6)
        << "the 6D constraint should pin the whole twist";
  }
}

TEST_F(TwistConstraintTest, ZeroTwistSatisfiesAFlatFootAtTheReferenceHeight) {
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  const vector_t state =
      makeState(vector3_t(0.3, -0.1, 0.0), vector3_t(0.0, 0.0, 0.9));
  const vector_t value = constraint.getValue(
      /*time=*/0.0, state, makeInput(vector3_t::Zero(), vector3_t::Zero()),
      PreComputation());
  EXPECT_TRUE(value.isZero(kTol)) << "a flat, still foot on the ground plane "
                                     "should satisfy the constraint: "
                                  << value.transpose();
}

TEST_F(TwistConstraintTest, TiltRowsStillActAsAProportionalDerivativeLaw) {
  // A tilted foot whose tilt is being removed at exactly the rate the PD law
  // asks for should satisfy the orientation rows, which is only true if the
  // rate mapping is the true derivative of the orientation error.
  const scalar_t orientationGain = 0.1;
  const scalar_t angularVelocityGain = 0.01;
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6,
      makeFootConfig(/*positionGainZ=*/1.0, orientationGain,
                     /*linearVelocityGain=*/0.1, angularVelocityGain));
  constraint.setConstrainYawRateAboutNormal(true);

  const vector_t state =
      makeState(vector3_t::Zero(), vector3_t(0.12, -0.09, 0.4));
  const vector3_t tiltEeRtSurfaceEwrtWorld =
      kinematics_.getTiltEesRtSurfaceEwrtWorld(state, {vector3_t::UnitZ()})
          .front();

  // Numerically find the angular velocity whose residual is zero by solving the
  // linearized rows.
  const VectorFunctionLinearApproximation approx =
      constraint.getLinearApproximation(
          /*time=*/0.0, state, makeInput(vector3_t::Zero(), vector3_t::Zero()),
          PreComputation());
  const matrix_t angularBlock = approx.dfdu.bottomRightCorner(3, 3);
  const vector3_t residualAtRest = approx.f.tail(3);
  const vector3_t angvelEeRtWorldEwrtWorld =
      angularBlock.fullPivLu().solve(-residualAtRest);

  const vector_t value = constraint.getValue(
      /*time=*/0.0, state,
      makeInput(vector3_t::Zero(), angvelEeRtWorldEwrtWorld), PreComputation());
  EXPECT_TRUE(value.tail(3).isZero(1.0e-9))
      << "orientation rows should vanish at the PD solution: "
      << value.tail(3).transpose();
  EXPECT_GT(tiltEeRtSurfaceEwrtWorld.norm(), 1.0e-3)
      << "the test state should actually be tilted";
  // Removing the tilt requires rotating about an axis perpendicular to the
  // plane normal.
  EXPECT_GT(angvelEeRtWorldEwrtWorld.head<2>().norm(), 1.0e-3);
}

// ==================== Value and linearization agree ====================

TEST_F(TwistConstraintTest, LinearApproximationMatchesTheValue) {
  for (const size_t numConstraints : {size_t{3}, size_t{6}}) {
    EndEffectorKinematicsTwistConstraint constraint(kinematics_, numConstraints,
                                                    makeFootConfig());
    const vector_t state =
        makeState(vector3_t(0.2, 0.1, 0.03), vector3_t(0.1, -0.05, 0.6));
    const vector_t input =
        makeInput(vector3_t(0.4, -0.2, 0.1), vector3_t(0.3, 0.2, -0.5));

    const vector_t value =
        constraint.getValue(/*time=*/0.0, state, input, PreComputation());
    const VectorFunctionLinearApproximation approx =
        constraint.getLinearApproximation(/*time=*/0.0, state, input,
                                          PreComputation());
    EXPECT_EQ(constraint.getNumConstraints(0.0), numConstraints);
    EXPECT_EQ(static_cast<size_t>(value.size()), numConstraints);
    EXPECT_TRUE(approx.f.isApprox(value, 1.0e-9))
        << "n=" << numConstraints << ": value " << value.transpose()
        << " vs approximation " << approx.f.transpose();
  }
}

TEST_F(TwistConstraintTest, InputJacobianMatchesFiniteDifferences) {
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  constraint.setConstrainYawRateAboutNormal(true);
  const vector_t state =
      makeState(vector3_t(0.2, 0.1, 0.03), vector3_t(0.1, -0.05, 0.6));
  const vector_t input =
      makeInput(vector3_t(0.4, -0.2, 0.1), vector3_t(0.3, 0.2, -0.5));

  const VectorFunctionLinearApproximation approx =
      constraint.getLinearApproximation(/*time=*/0.0, state, input,
                                        PreComputation());
  matrix_t finiteDifference = matrix_t::Zero(6, kInputDim);
  const scalar_t eps = 1.0e-6;
  for (size_t i = 0; i < kInputDim; ++i) {
    vector_t plus = input;
    vector_t minus = input;
    plus(i) += eps;
    minus(i) -= eps;
    finiteDifference.col(i) =
        (constraint.getValue(/*time=*/0.0, state, plus, PreComputation()) -
         constraint.getValue(/*time=*/0.0, state, minus, PreComputation())) /
        (2.0 * eps);
  }
  EXPECT_TRUE(approx.dfdu.isApprox(finiteDifference, 1.0e-6))
      << "dfdu =\n"
      << approx.dfdu << "\nfinite differences =\n"
      << finiteDifference;
}

TEST_F(TwistConstraintTest,
       OffDiagonalGainsAreAppliedByBothValueAndLinearization) {
  // The two code paths used to disagree for non-diagonal gain matrices: the
  // value applied the full gain row while the linearization only used the
  // diagonal 3x3 blocks.
  EndEffectorKinematicsTwistConstraint::Config config = makeFootConfig();
  config.Ax(0, 4) =
      0.7;  // x position row driven by the second orientation error component
  config.Av(1, 5) =
      0.3;  // y velocity row driven by the third orientation rate component
  config.Av(4, 0) = 0.2;  // orientation row driven by the linear velocity
  EndEffectorKinematicsTwistConstraint constraint(kinematics_,
                                                  /*numConstraints=*/6, config);
  constraint.setConstrainYawRateAboutNormal(true);

  const vector_t state =
      makeState(vector3_t(0.2, 0.1, 0.03), vector3_t(0.1, -0.05, 0.6));
  const vector_t input =
      makeInput(vector3_t(0.4, -0.2, 0.1), vector3_t(0.3, 0.2, -0.5));
  const vector_t value =
      constraint.getValue(/*time=*/0.0, state, input, PreComputation());
  const VectorFunctionLinearApproximation approx =
      constraint.getLinearApproximation(/*time=*/0.0, state, input,
                                        PreComputation());
  EXPECT_TRUE(approx.f.isApprox(value, 1.0e-9))
      << "value " << value.transpose() << " vs approximation "
      << approx.f.transpose();

  matrix_t finiteDifference = matrix_t::Zero(6, kInputDim);
  const scalar_t eps = 1.0e-6;
  for (size_t i = 0; i < kInputDim; ++i) {
    vector_t plus = input;
    vector_t minus = input;
    plus(i) += eps;
    minus(i) -= eps;
    finiteDifference.col(i) =
        (constraint.getValue(/*time=*/0.0, state, plus, PreComputation()) -
         constraint.getValue(/*time=*/0.0, state, minus, PreComputation())) /
        (2.0 * eps);
  }
  EXPECT_TRUE(approx.dfdu.isApprox(finiteDifference, 1.0e-6))
      << "dfdu =\n"
      << approx.dfdu << "\nfinite differences =\n"
      << finiteDifference;
}

// ==================== Translation-only behavior is unchanged
// ====================

TEST_F(TwistConstraintTest, TranslationOnlyConstraintIgnoresOrientation) {
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/3, makeFootConfig());
  const vector_t state =
      makeState(vector3_t(0.2, 0.1, 0.0), vector3_t(0.2, -0.1, 0.4));
  const vector_t input =
      makeInput(vector3_t::Zero(), vector3_t(0.5, -0.3, 0.9));

  const vector_t value =
      constraint.getValue(/*time=*/0.0, state, input, PreComputation());
  EXPECT_EQ(value.size(), 3);
  EXPECT_TRUE(value.isZero(kTol)) << "a translation-only constraint should not "
                                     "react to a tilted, rotating foot: "
                                  << value.transpose();

  const VectorFunctionLinearApproximation approx =
      constraint.getLinearApproximation(/*time=*/0.0, state, input,
                                        PreComputation());
  EXPECT_TRUE(approx.dfdu.rightCols(3).isZero(kTol))
      << "the angular columns should stay empty for a 3-row constraint";
}

TEST_F(TwistConstraintTest, HeightOffsetEntersThroughTheConstantTerm) {
  // ZeroVelocityConstraintCppAd writes the terrain height into b[2]; the foot
  // has to sit at that height.
  EndEffectorKinematicsTwistConstraint::Config config = makeFootConfig();
  const scalar_t refPosEeRtWorldEwrtWorldZ = 0.07;
  config.b(2) = -config.Ax(2, 2) * refPosEeRtWorldEwrtWorldZ;
  EndEffectorKinematicsTwistConstraint constraint(kinematics_,
                                                  /*numConstraints=*/6, config);

  const vector_t atHeight = constraint.getValue(
      /*time=*/0.0,
      makeState(vector3_t(0.0, 0.0, refPosEeRtWorldEwrtWorldZ),
                vector3_t::Zero()),
      makeInput(vector3_t::Zero(), vector3_t::Zero()), PreComputation());
  EXPECT_TRUE(atHeight.isZero(kTol)) << atHeight.transpose();

  const vector_t tooLow = constraint.getValue(
      /*time=*/0.0, makeState(vector3_t::Zero(), vector3_t::Zero()),
      makeInput(vector3_t::Zero(), vector3_t::Zero()), PreComputation());
  EXPECT_NEAR(tooLow(2), -config.Ax(2, 2) * refPosEeRtWorldEwrtWorldZ, kTol);
}

// ==================== Non-flat ground ====================

TEST_F(TwistConstraintTest, ThePatchNormalIsRespected) {
  EndEffectorKinematicsTwistConstraint constraint(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  constraint.setConstrainYawRateAboutNormal(true);
  const vector3_t normalSurfaceEwrtWorld =
      vector3_t(0.2, 0.0, 1.0).normalized();
  // The patch of a slope: p_R_w carries its normal onto the patch's z axis.
  const vector3_t axis = vector3_t::UnitZ().cross(normalSurfaceEwrtWorld);
  const scalar_t angle = std::asin(axis.norm());
  const matrix3_t rotmatWorldRtSurface =
      rotationFromRotationVector(axis.normalized() * angle).transpose();
  ASSERT_TRUE(rotmatWorldRtSurface.row(2).transpose().isApprox(
      normalSurfaceEwrtWorld, kTol));
  constraint.setRotmatWorldRtSurface(rotmatWorldRtSurface);

  // A foot aligned with the slope and at rest satisfies the orientation rows.
  const vector_t alignedState =
      makeState(vector3_t::Zero(), axis.normalized() * angle);
  const vector_t value = constraint.getValue(
      /*time=*/0.0, alignedState,
      makeInput(vector3_t::Zero(), vector3_t::Zero()), PreComputation());
  EXPECT_TRUE(value.tail(3).isZero(1.0e-9))
      << "a foot aligned with the slope should have no orientation error: "
      << value.tail(3).transpose();

  // Spinning about the slope normal is still detected.
  const vector3_t zAxisEeEwrtWorld =
      AnalyticEndEffectorKinematics::getRotmatEeRtWorld(alignedState) *
      vector3_t::UnitZ();
  const vector_t spinning = constraint.getValue(
      /*time=*/0.0, alignedState,
      makeInput(vector3_t::Zero(), 0.4 * zAxisEeEwrtWorld), PreComputation());
  EXPECT_GT(std::abs(spinning(5)), 1.0e-6);
}

// ==================== The patch frame ====================

/** The rotation vector of `rotmat`. */
vector3_t rotationVectorFromMatrix(const matrix3_t& rotmat) {
  const Eigen::AngleAxis<scalar_t> angleAxis(rotmat);
  return angleAxis.angle() * angleAxis.axis();
}

TEST_F(TwistConstraintTest, PatchFrameRowsAreTheWorldRowsOfTheRotatedFoot) {
  // A foot on a patch p_R_w reads, in the patch's frame, what the world-frame
  // constraint reads of the same foot carried by p_R_w: its position, its
  // orientation, its velocities and the patch's normal are all rotated, and
  // the patch normal is carried onto the world z axis.
  const matrix3_t rotmatWorldRtSurface =
      rotationFromRotationVector(vector3_t(0.25, -0.4, 0.3));
  EndEffectorKinematicsTwistConstraint::Config config = makeFootConfig();
  config.b(2) = -0.3;
  EndEffectorKinematicsTwistConstraint patched(kinematics_,
                                               /*numConstraints=*/6, config);
  patched.setConstrainYawRateAboutNormal(true);
  patched.setRotmatWorldRtSurface(rotmatWorldRtSurface);
  EndEffectorKinematicsTwistConstraint world(kinematics_,
                                             /*numConstraints=*/6, config);
  world.setConstrainYawRateAboutNormal(true);

  const vector3_t posEeRtWorldEwrtWorld(0.1, -0.2, 0.35);
  const vector3_t rotvecEeRtWorld(0.05, 0.1, -0.2);
  const vector3_t linvelEeRtWorldEwrtWorld(0.3, -0.1, 0.2);
  const vector3_t angvelEeRtWorldEwrtWorld(-0.2, 0.4, 0.1);
  const vector_t state = makeState(posEeRtWorldEwrtWorld, rotvecEeRtWorld);
  const vector_t input =
      makeInput(linvelEeRtWorldEwrtWorld, angvelEeRtWorldEwrtWorld);
  const vector_t carriedState =
      makeState(rotmatWorldRtSurface * posEeRtWorldEwrtWorld,
                rotationVectorFromMatrix(
                    rotmatWorldRtSurface *
                    AnalyticEndEffectorKinematics::getRotmatEeRtWorld(state)));
  const vector_t carriedInput =
      makeInput(rotmatWorldRtSurface * linvelEeRtWorldEwrtWorld,
                rotmatWorldRtSurface * angvelEeRtWorldEwrtWorld);

  const vector_t value =
      patched.getValue(/*time=*/0.0, state, input, PreComputation());
  EXPECT_TRUE(value.isApprox(world.getValue(/*time=*/0.0, carriedState,
                                            carriedInput, PreComputation()),
                             kTol))
      << value.transpose();

  // The input Jacobian of the carried foot, pulled back through the input
  // rotation blockdiag(p_R_w, p_R_w): the twist approximation is exact.
  const VectorFunctionLinearApproximation patchedLinear =
      patched.getLinearApproximation(/*time=*/0.0, state, input,
                                     PreComputation());
  const VectorFunctionLinearApproximation worldLinear =
      world.getLinearApproximation(/*time=*/0.0, carriedState, carriedInput,
                                   PreComputation());
  EXPECT_TRUE(patchedLinear.f.isApprox(value, kTol));
  matrix_t inputFrameChange = matrix_t::Zero(kInputDim, kInputDim);
  inputFrameChange.topLeftCorner<3, 3>() = rotmatWorldRtSurface;
  inputFrameChange.bottomRightCorner<3, 3>() = rotmatWorldRtSurface;
  EXPECT_TRUE(
      patchedLinear.dfdu.isApprox(worldLinear.dfdu * inputFrameChange, kTol));
}

TEST_F(TwistConstraintTest, TheIdentityPatchIsTheWorldFrame) {
  EndEffectorKinematicsTwistConstraint patched(
      kinematics_, /*numConstraints=*/6, makeFootConfig());
  patched.setRotmatWorldRtSurface(matrix3_t::Identity());
  EndEffectorKinematicsTwistConstraint world(kinematics_, /*numConstraints=*/6,
                                             makeFootConfig());
  const vector_t state =
      makeState(vector3_t(0.1, 0.2, 0.05), vector3_t(0.1, -0.05, 0.2));
  const vector_t input =
      makeInput(vector3_t(0.2, 0.1, -0.3), vector3_t(0.3, -0.2, 0.1));
  EXPECT_TRUE(patched.getValue(/*time=*/0.0, state, input, PreComputation())
                  .isApprox(world.getValue(/*time=*/0.0, state, input,
                                           PreComputation()),
                            kTol));
  // Cleared, it evaluates the world-frame rows again.
  patched.clearRotmatWorldRtSurface();
  EXPECT_FALSE(patched.getRotmatWorldRtSurface().has_value());
  EXPECT_EQ(patched.getValue(/*time=*/0.0, state, input, PreComputation()),
            world.getValue(/*time=*/0.0, state, input, PreComputation()));
}

// Both constraints act on one end effector; kinematics of two is a programming
// error the constructors refuse with an ABSL_CHECK, which ends the process with
// its message.
TEST(EndEffectorKinematicsConstraintDeathTest,
     ConstructorsRefuseMoreThanOneEndEffector) {
  const AnalyticEndEffectorKinematics twoFeet({"left_foot", "right_foot"});
  EXPECT_DEATH(EndEffectorKinematicsTwistConstraint(
                   twoFeet, /*numConstraints=*/6, makeFootConfig()),
               "only accepts a single end-effector");
  EndEffectorKinematicsLinearVelConstraint::Config linearConfig;
  linearConfig.b = vector_t::Zero(1);
  linearConfig.Av = matrix_t::Zero(1, 3);
  EXPECT_DEATH(EndEffectorKinematicsLinearVelConstraint(
                   twoFeet, /*numConstraints=*/1, linearConfig),
               "only accepts a single end-effector");
}

}  // namespace
}  // namespace ocs2::legged
