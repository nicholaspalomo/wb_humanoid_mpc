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

#include <cmath>
#include <cstddef>

#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/locomotion_heuristics/LocomotionHeuristic.h"

namespace ocs2::legged {

/**
 * Everything a foothold heuristic is allowed to see about one swing foot's
 * landing.
 *
 * Built per touch-down by SwitchedModelReferenceManager::footholdContext() from
 * measurements latched once per solve (captureMeasuredState()), the commands at
 * the touch-down time, and the mode schedule - see the three kinds of field
 * below. Latching the measurements also keeps the promise made in
 * LocomotionHeuristic: no heuristic ever touches the Pinocchio model, so none
 * of them needs a per-thread copy of it.
 */
struct FootholdHeuristicContext {
  // Three distinct kinds of field. PREDICTED: where the base will be when this
  // foot lands, because Bledt's H_r is relative to the hip at the step's own
  // time. MEASURED at the last solve and latched: the feedback quantities the
  // capture point closes its loop on, with the command at that same instant to
  // compare them with. COMMANDED at the touch-down time: what the operator
  // asked for, which the Raibert-style leads are proportional to.

  /** Which contact is landing, an index into ModelSettings::contactNames; on
   * a biped kContactLeftIndex or kContactRightIndex. */
  size_t contactIndex = 0;
  /** The leg the landing contact belongs to, an index into
   * ModelSettings::legs; on a biped the same as contactIndex (legs "left" and
   * "right"). */
  size_t legIndex = 0;
  /**
   * The lateral sign of the leg (ModelSettings::Leg::lateralSign): +1 for a leg
   * on the left and -1 for one on the right, exactly as the biped's left and
   * right foot have always been.
   *
   * Every lateral coefficient in this family is multiplied by it, so that one
   * number in the task file describes every leg and the legs step to their own
   * sides of the body rather than all to the left.
   */
  scalar_t side = 1.0;
  /**
   * [m] Where the landing contact stands relative to the base at the nominal
   * posture, in the heading frame, with the vertical dropped
   * (LocomotionHeuristicModelParameters::nomPosContactsRtBaseEwrtHeadingXy).
   * The `nominal_stance` anchor (nominal_foothold.anchor) places the contact
   * there relative to the predicted base; zero while the reference manager has
   * no nominal posture (configureNominalStance()).
   */
  vector2_t nomPosContactRtBaseEwrtHeadingXy = vector2_t::Zero();
  /** [m] PREDICTED base position in the world at the touch-down: measured at
   * the last solve, carried forward by the command. */
  vector2_t posBaseRtWorldEwrtWorldXy = vector2_t::Zero();
  /** [rad] PREDICTED base yaw at the touch-down; the heading every base-frame
   * offset below is rotated by. */
  scalar_t yawBaseRtWorld = 0.0;
  /** [m/s] MEASURED center-of-mass velocity in the world at the last solve;
   * on the whole body the base velocity stands in for it
   * (getProxyLinvelComRtWorldEwrtWorld()). */
  vector2_t measProxyLinvelComRtWorldEwrtWorldXy = vector2_t::Zero();
  /**
   * [m/s] COMMANDED base linear velocity in the world at the last solve: the
   * command at the instant `measProxyLinvelComRtWorldEwrtWorldXy` was measured,
   * which is what a velocity ERROR has to compare it with. The command at the
   * touch-down below is a different vector whenever the command turns or ramps:
   * comparing the measurement with it reads a perfectly tracked turn as an
   * error of |v| times the angle turned by the touch-down.
   */
  vector2_t prevCmdLinvelBaseRtWorldEwrtWorldXy = vector2_t::Zero();
  /** [m/s] COMMANDED base linear velocity in the world at the touch-down time.
   */
  vector2_t cmdLinvelBaseRtWorldEwrtWorldXy = vector2_t::Zero();
  /** [rad/s] COMMANDED yaw rate at the touch-down time. */
  scalar_t cmdRateYawBaseRtWorld = 0.0;
  /** [m] MEASURED center-of-mass height above the mean foot height at the last
   * solve; the pendulum length. */
  scalar_t measPosComRtFeetmeanEwrtWorldZ = 0.0;
  /**
   * [s] Duration of the stance this foot begins by landing, from the mode
   * schedule; 0 when the schedule does not say. Raibert's placement is half of
   * it times the velocity, and the gait scheduler changes it with the commanded
   * speed, which is why the stepping heuristics have terms proportional to it
   * as well as Bledt's constant ones.
   */
  scalar_t stanceDuration = 0.0;
};

/**
 * A heuristic that shapes WHERE THE SWING FOOT LANDS: Bledt's H_r (Appendix C,
 * the r rows of both tables).
 *
 * The contribution is an additive offset, in the WORLD frame and in the ground
 * plane, to the landing target
 * SwitchedModelReferenceManager::getNomPosFootRtWorldEwrtWorldXy() would
 * otherwise return. Ground-projected because every layer of this stack assumes
 * flat ground and the landing height is owned by the swing trajectory planner,
 * which interpolates it from `posSurfaceRtWorldEwrtWorldZ`; a heuristic that
 * also had an opinion about height would be a second, conflicting one.
 *
 * THREE PRECONDITIONS, all checked by LocomotionHeuristicLayer::Create() at
 * start-up rather than discovered in simulation - two refused, one warned
 * about:
 *
 *  - NOT WITH AN ONLINE CONTACT PLANNER. ContactPlanningReferenceManager
 * overrides getSwingFootReference() and never calls
 * getNomPosFootRtWorldEwrtWorldXy(), so a foothold heuristic listed alongside
 * `contactScheduleSource: contact_planner` would do nothing at all, silently.
 * Refusing it is also appropriate on the merits: these heuristics ARE the
 * analytic alternative to an optimization-based foothold planner, and running
 * both is two opinions fighting over one variable. The combination is rejected.
 *  - SOMETHING MUST KEEP THE FEET APART. The anchor takes its lateral
 * separation from half of
 * `nominal_foothold.nom_pos_lfoot_rt_rfoot_ewrt_heading_y` to each side of the
 * predicted base (the `step_width` anchor), from each contact's nominal stance
 * point (the `nominal_stance` anchor), or - with `hip_centered_stepping`
 * listed - from the hips. With the step_width anchor, the step width at 0 and
 * no hip_centered_stepping, every other heuristic would correct a target on
 * the base's own lateral line and both feet would be aimed at the same point.
 * That combination is rejected too.
 *  - THE FOOT COST'S XY WEIGHTS MUST BE NON-ZERO.
 * `task_space_foot_cost.weights.pos_x` and `pos_y` gate this whole channel and
 * are 0 on every robot shipped here, because with `zero_velocity` in
 * `hard_constraints` the stance foot is pinned by the schedule and placement
 * follows from it. A landing target multiplied by a zero weight is dead weight,
 * so Create() warns (LocomotionHeuristicEnvironment::footholdIsUntracked)
 * rather than letting the operator tune coefficients that cannot move anything.
 *
 * Like every LocomotionHeuristic, its const methods are safe to call
 * concurrently; configure() is not, and must not run while they do.
 */
class FootholdHeuristic : public LocomotionHeuristic {
 public:
  ~FootholdHeuristic() override = default;

  /**
   * The world-frame, ground-plane offset this heuristic contributes to the
   * landing target.
   *
   * Must be a pure function of its coefficients and `context`; see
   * LocomotionHeuristic for why.
   */
  virtual vector2_t computeOffsetPosFootRtWorldEwrtWorldXy(
      const FootholdHeuristicContext& context) const = 0;

  /**
   * True when this heuristic MOVES THE ANCHOR of the foothold reference rather
   * than nudging it.
   *
   * Only `hip_centered_stepping` does: it replaces "a step width to the side of
   * the stance foot" with "under this foot's own hip", which is a different
   * landmark, not a correction to the existing one. It is the term Bledt sums
   * the velocity-dependent ones on top of (dissertation figure 4-8), so the
   * layer warns when it is listed alone and when it is not listed at all while
   * others are - the two configurations in which the sum is not the one the
   * dissertation validates.
   */
  virtual bool movesAnchor() const { return false; }
};

/** Rotates `planarVector` by `angle` [rad] about the vertical: the components
 * in the heading frame into the world's for angle = yaw_base_rt_world, and back
 * for -yaw_base_rt_world. */
inline vector2_t rotateAboutVertical(const vector2_t& planarVector,
                                     scalar_t angle) {
  const scalar_t cosAngle = std::cos(angle);
  const scalar_t sinAngle = std::sin(angle);
  return vector2_t(cosAngle * planarVector.x() - sinAngle * planarVector.y(),
                   sinAngle * planarVector.x() + cosAngle * planarVector.y());
}

}  // namespace ocs2::legged
