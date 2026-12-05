/******************************************************************************
Copyright (c) 2025, Manuel Yves Galliker. All rights reserved.
Copyright (c) 2024, 1X Technologies. All rights reserved.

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

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>

#include "absl/base/nullability.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "ocs2_core/Dimensions.h"
#include "ocs2_core/PreComputation.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/automatic_differentiation/Types.h"
#include "ocs2_core/cost/StateInputGaussNewtonCostAd.h"
#include "ocs2_core/reference/TargetTrajectories.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"
#include "pinocchio/multibody/fwd.hpp"

#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcRobotModelBase.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/config/costs/TaskSpaceCostFromConfig.h"
#include "legged_common_mpc/reference_manager/SwitchedModelReferenceManager.h"

namespace ocs2::legged {

/**
 * The swing-foot tracking cost of the centroidal MPC (task_space_foot_cost):
 * the pose and twist of one foot against the swing trajectory and the landing
 * target the reference manager plans for it, weighted by task_space_foot_cost
 * and, near touch-down, by the swing planner's impact proximity. Every
 * reference is read from the reference manager, not from the solver's target
 * (getParameters()):
 *
 *  - the height and the vertical velocity are the swing trajectory planner's
 * (getDesPosFootRtWorldEwrtWorldZ(), getDesLinvelFootRtWorldEwrtWorldZ()), the
 * references of the normal-velocity constraint too: the planned swing height in
 * swing, the ground the planner was built on (the reference manager's terrain
 * height) in stance;
 *  - the horizontal position and velocity are the swing foot reference's when
 * it has a landing target (getSwingFootReference()). Without one the xy
 * position weights are 0, and the xy velocity tracks the commanded base
 *    velocity (getSwingRefLinvelFootRtWorldEwrtWorldXy()) with
 * swing_velocity_reference_weight in place of linvel_x / _y;
 *  - the orientation residual is in radians, so its weights are per rad^2 like
 * those of the end-effector costs (computeTaskSpaceErrors()): the tilt of the
 * foot from the reference plane as a rotation vector in world axes
 *    (tiltAngleToPlane()), whose third entry the planned foot yaw replaces when
 * there is one (footYawError(), the wrapped yaw error). Only the contact
 * planner's heading model plans a foot yaw. Without one the third entry is the
 *    tilt's, 0 on flat ground, and weights.rotvec_z weighs next to
 * nothing: CentroidalMpcInterface warns at start-up.
 *
 * A 3-DoF contact (ModelSettings::isPointContact()) has no orientation to
 * track: its rotvec and angular-velocity weights are held at zero, at
 * construction and by every setWeights() of a hot reload. The residual and
 * its CppAD library are the same for a fixed point and a 6-DoF contact; the
 * weights are parameters of the library. A rolling contact's frame is its
 * wheel center, so its position residual is the contact point's, the frame
 * less the wheel radius along world z (contact/RollingContact.h), taped in a
 * library of its own (kRollingContactLibrarySuffix); its velocity residual is
 * the wheel center's, which the contact point shares.
 *
 * Not thread-safe; the solver clones it per worker.
 */
class CentroidalMpcEndEffectorFootCost final
    : public StateInputCostGaussNewtonAd {
 public:
  /**
   * The cost name the interface builds the cost of the contact `footName` with,
   * which forms its CppAD library name
   * ("<it>" kLibraryVersionSuffix). The same string as its collection name
   * (taskSpaceKinematicsCostName(footName), CostTermNames.h) today, defined
   * apart on purpose: a rename of the term must not rename, and regenerate, the
   * library (testCostTermAndLibraryNames).
   */
  static std::string libraryName(absl::string_view footName) {
    return absl::StrCat(footName, "_TaskSpaceKinematicsCost");
  }

  /**
   * Appended to the cost name to form the CppAD library name: the version of
   * the residual, changed with every change of it, so that a library taped from
   * an earlier residual is never loaded in its place. "_yawRefHalfAngle" was
   * the wrapped yaw residual with the half-angle tilt -sin(theta / 2) u;
   * "_tiltAngle" is the tilt angle theta u (tiltAngleToPlane()).
   */
  static constexpr char kLibraryVersionSuffix[] = "_tiltAngle";

  /**
   * Appended after kLibraryVersionSuffix to the library of a rolling contact
   * (ModelSettings::isRollingContact()), whose position residual is the
   * contact point, the wheel center less the wheel radius along world z: a
   * residual of its own, so that no library of a fixed point's residual is
   * ever loaded in its place.
   */
  static constexpr char kRollingContactLibrarySuffix[] = "_rollingContact";

  /**
   * The cost of the contact `contactIndex` with the task file's `settings`
   * (taskSpaceFootCostFromConfig()): its weights, active phases and swing
   * velocity reference weight. `referenceManager` is retained and must outlive
   * the cost and every clone of it; the model and the interface are copied.
   * Builds or loads the CppAD library `costName` kLibraryVersionSuffix.
   */
  CentroidalMpcEndEffectorFootCost(
      const SwitchedModelReferenceManager& referenceManager,
      const TaskSpaceFootCostSettings& settings,
      const PinocchioInterface& pinocchioInterface,
      const MpcRobotModelBase<ad_scalar_t>& mpcRobotModelAD,
      size_t contactIndex,
      absl::string_view costName,
      const ModelSettings& modelSettings);

  ~CentroidalMpcEndEffectorFootCost() override = default;
  CentroidalMpcEndEffectorFootCost* absl_nonnull clone() const override {
    return new CentroidalMpcEndEffectorFootCost(*this);
  }
  // Copied only by clone(), whose copy constructor is private; never assigned
  // or moved.
  CentroidalMpcEndEffectorFootCost& operator=(
      const CentroidalMpcEndEffectorFootCost&) = delete;
  CentroidalMpcEndEffectorFootCost(CentroidalMpcEndEffectorFootCost&&) = delete;
  CentroidalMpcEndEffectorFootCost& operator=(
      CentroidalMpcEndEffectorFootCost&&) = delete;

  vector_t getParameters(scalar_t time,
                         const TargetTrajectories& targetTrajectories,
                         const PreComputation& preComputation) const override;

  bool isActive(scalar_t time) const override {
    if (!isActive_) return false;
    return activeInStance_ ||
           !referenceManagerPtr_->isInContact(time, contactIndex_);
  }

  void setActive(bool active) { isActive_ = active; }
  bool getActive() const { return isActive_; }

  void setActiveInStance(bool activeInStance) {
    activeInStance_ = activeInStance;
  }

  /**
   * Sets the task_space_foot_cost weights (EndEffectorKinematicsWeights::
   * toVector() order). On a 3-DoF contact the orientation and angular-velocity
   * entries are stored as zero whatever `weights` gives them.
   */
  void setWeights(const vector12_t& weights) {
    sqrtWeights_ = contactWeights(weights).cwiseSqrt();
  }
  void getWeights(vector12_t& weights) const {
    weights = sqrtWeights_.cwiseProduct(sqrtWeights_);
  }

  /**
   * Sets the weight of the x and y linear velocity errors of a swing without a
   * landing target, against the commanded base velocity
   * (task_space_foot_cost.swing_velocity_reference_weight; non-negative, as the
   * conversion checks).
   */
  void setSwingVelocityReferenceWeight(scalar_t weight) {
    swingVelocityReferenceSqrtWeight_ = std::sqrt(weight);
  }
  /** Returns the weight setSwingVelocityReferenceWeight() set. Kept for the
   * parameter updater's tests: the weight reaches getParameters() only in a
   * swing without a landing target, which an interface's reference manager has
   * only before its first measured state. */
  scalar_t getSwingVelocityReferenceWeight() const {
    return swingVelocityReferenceSqrtWeight_ *
           swingVelocityReferenceSqrtWeight_;
  }

  /**
   * The yaw error of a foot whose orientation is `rotmatFootRtWorld` against
   * the planned foot yaw `desYawFootRtWorld`, wrapped to
   * (-pi, pi): the third orientation residual when `hasYawReference` is 1. When
   * it is 0 the reference is replaced by the foot's own heading, and the error
   * is exactly zero.
   *
   * With h the unit heading of the foot, (R00, R10) / |(R00, R10)|, and r the
   * unit reference heading, the error is 2 atan(s / (1 + c)) with s = r x h =
   * rx hy - ry hx and c = h . r: for h = (cos yaw, sin yaw) and r = (cos ref,
   * sin ref) they are sin(yaw - ref) and cos(yaw - ref), so the error is yaw -
   * ref wrapped to (-pi, pi), positive when the foot has turned past its
   * reference. It is the half-angle form of atan2(s, c), the same number for
   * every error short of pi. It replaces atan2(sin(yaw - ref), cos(yaw - ref))
   * with yaw = atan2(R10, R00). CppAD evaluates both branches of an atan2, one
   * of which divides by its first argument, so at a foot yaw of exactly zero
   * (the simulator's reset pose, MuJoCo's own reset pose, any pose built from a
   * zero base yaw), the derivative of the error was 0 * inf = NaN. Multiplying
   * the term by a zero hasYawReference did not help, 0 * NaN being NaN, and
   * every QP of a swing of that foot failed.
   *
   * A template, so that the residual the CppAD model is taped from can be
   * evaluated in double precision by the tests.
   */
  template <typename SCALAR>
  static SCALAR footYawError(
      const Eigen::Matrix<SCALAR, kPositionDim, kPositionDim>&
          rotmatFootRtWorld,
      const SCALAR& desYawFootRtWorld,
      const SCALAR& hasYawReference) {
    using std::atan;
    using std::cos;
    using std::sin;
    using std::sqrt;
    const SCALAR one(1.0);
    const SCALAR planarNorm =
        sqrt(rotmatFootRtWorld(0, 0) * rotmatFootRtWorld(0, 0) +
             rotmatFootRtWorld(1, 0) * rotmatFootRtWorld(1, 0));
    const SCALAR dirFootEwrtWorldX = rotmatFootRtWorld(0, 0) / planarNorm;
    const SCALAR dirFootEwrtWorldY = rotmatFootRtWorld(1, 0) / planarNorm;
    const SCALAR desDirFootEwrtWorldX =
        hasYawReference * cos(desYawFootRtWorld) +
        (one - hasYawReference) * dirFootEwrtWorldX;
    const SCALAR desDirFootEwrtWorldY =
        hasYawReference * sin(desYawFootRtWorld) +
        (one - hasYawReference) * dirFootEwrtWorldY;
    const SCALAR sine = dirFootEwrtWorldY * desDirFootEwrtWorldX -
                        dirFootEwrtWorldX * desDirFootEwrtWorldY;
    const SCALAR cosine = dirFootEwrtWorldX * desDirFootEwrtWorldX +
                          dirFootEwrtWorldY * desDirFootEwrtWorldY;
    return SCALAR(kDoubleAngleFactor) * atan(sine / (one + cosine));
  }

 private:
  /**
   * The factor of the half-angle form atan2(s, c) = 2 atan(s / (1 + c))
   * footYawError() evaluates: atan(s / (1 + c)) is the half angle, which it
   * takes back to the angle.
   */
  static constexpr double kDoubleAngleFactor = 2.0;

  CentroidalMpcEndEffectorFootCost(
      const CentroidalMpcEndEffectorFootCost& other);

  /** Returns `weights` with the orientation and angular-velocity entries
   * zeroed on a 3-DoF contact, and unchanged on a 6-DoF one. */
  vector12_t contactWeights(const vector12_t& weights) const;

  ad_vector_t costVectorFunction(ad_scalar_t time,
                                 const ad_vector_t& state,
                                 const ad_vector_t& input,
                                 const ad_vector_t& parameters) override;

  const SwitchedModelReferenceManager* absl_nonnull referenceManagerPtr_;

  vector12_t sqrtWeights_;
  // The square root of the swing velocity reference weight
  // (setSwingVelocityReferenceWeight()).
  scalar_t swingVelocityReferenceSqrtWeight_;
  bool isActive_ = true;
  bool activeInStance_ = false;

  size_t contactIndex_;
  // Whether the contact is a 3-DoF one, whose orientation weights stay zero.
  bool pointContact_ = false;
  // [m] The wheel radius of a rolling contact, whose frame is the wheel
  // center; 0 for any other contact. Taped as a constant.
  scalar_t wheelRadius_ = 0.0;
  const pinocchio::FrameIndex frameID_;
  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  std::unique_ptr<MpcRobotModelBase<ad_scalar_t>> mpcRobotModelAdPtr_;
};

}  // namespace ocs2::legged
