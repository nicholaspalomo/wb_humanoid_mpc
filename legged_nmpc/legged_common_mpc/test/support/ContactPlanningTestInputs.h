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

#include "absl/status/status.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"

#include "legged_common_mpc/common/BipedFeet.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/contact_planning/ContactPlan.h"
#include "legged_common_mpc/contact_planning/ContactPlanningConfig.h"

// The contact planner configurations and inputs the planner tests share: the
// point-mass mixed-integer (LIP) planner's and the H-LIP planner's. Each
// configuration is checked to validate (a failed expectation otherwise).

namespace ocs2::legged {

/** Returns the LIP planner on a 12-node, 0.1 s grid with the shared gait
 * limits; no heading model. */
inline ContactPlanningConfig lipPlannerTestConfig() {
  ContactPlanningConfig config;
  config.planner.dt = 0.1;
  config.planner.numNodes = 12;
  config.planner.commitTime = 0.0;
  config.shared.nomPosComRtFeetmeanEwrtWorldZ = 0.85;
  config.shared.gaitLimits.minSwingDuration = 0.3;
  config.shared.gaitLimits.maxSwingDuration = 0.5;
  config.shared.gaitLimits.minContactDuration = 0.15;
  config.shared.gaitLimits.minDoubleSupportDuration = 0.1;
  EXPECT_EQ(config.validateStatus(), absl::OkStatus());
  return config;
}

/** Returns lipPlannerTestConfig() with the search limits of the tests that
 * solve: 3000 branch-and-bound nodes, 10 s per solve and 2 s of event-shift
 * local search. */
inline ContactPlanningConfig lipPlannerSolveTestConfig() {
  ContactPlanningConfig config = lipPlannerTestConfig();
  config.planner.maxBranchAndBoundNodes = 3000;
  config.planner.maxSolveTime = 10.0;
  config.eventShiftLocalSearch.maxTime = 2.0;
  EXPECT_EQ(config.validateStatus(), absl::OkStatus());
  return config;
}

/** Returns `config` with the heading model, its yaw torque budget (20 N m per
 * foot, 40 N m in double support) and a hip yaw range of +-0.5 rad. */
inline ContactPlanningConfig withTestHeadingModel(
    ContactPlanningConfig config) {
  config.setHeadingModel(true);
  config.yawTorqueBudgetParameters.maxTorqueFootEwrtFootZ = 20.0;
  config.yawTorqueBudgetParameters.doubleSupportMaxTorqueFeetmeanEwrtWorldZ =
      40.0;
  config.setSymmetricMaxYawFootRtBase(0.5);
  EXPECT_EQ(config.validateStatus(), absl::OkStatus());
  return config;
}

/** Returns a LIP planner input at 3 s of a robot that has stood still for 5 s,
 * the feet 0.25 m apart about the origin. */
inline ContactPlannerInput lipStandingTestInput() {
  ContactPlannerInput input;
  input.time = 3.0;
  input.posFeetRtWorldEwrtWorldXy[0] = vector2_t(0.0, 0.125);
  input.posFeetRtWorldEwrtWorldXy[1] = vector2_t(0.0, -0.125);
  input.contacts = {true, true};
  input.phaseElapsedTime = {5.0, 5.0};
  input.inertiaComEwrtWorldZz = 10.0;
  return input;
}

/** [m] The nominal step width of hlipPlannerTestConfig(). */
inline constexpr scalar_t kHlipTestNomPosLfootRtRfootEwrtHeadingY = 0.25;

/** Returns the H-LIP planner on a 56-node, 0.025 s grid: 0.25 s single and
 * 0.05 s double support, a step width of
 * kHlipTestNomPosLfootRtRfootEwrtHeadingY. */
inline ContactPlanningConfig hlipPlannerTestConfig() {
  ContactPlanningConfig config;
  config.planner.type = "hlip";
  config.planner.dt = 0.025;
  config.planner.numNodes = 56;
  config.planner.commitTime = 0.05;
  config.shared.nomPosComRtFeetmeanEwrtWorldZ = 0.85;
  config.shared.gaitLimits.minSwingDuration = 0.25;
  config.shared.gaitLimits.maxSwingDuration = 0.35;
  config.shared.gaitLimits.minDoubleSupportDuration = 0.0;
  config.hlip.sspDuration = 0.25;
  config.hlip.dspDuration = 0.05;
  config.hlip.nomPosLfootRtRfootEwrtHeadingY =
      kHlipTestNomPosLfootRtRfootEwrtHeadingY;
  EXPECT_EQ(config.validateStatus(), absl::OkStatus());
  return config;
}

/** Returns an H-LIP planner input at 0 s of a robot that has stood in double
 * support for a while, the feet symmetric about the origin at the nominal step
 * width, commanded `cmdLinvelBaseRtWorldEwrtWorldXy`. */
inline ContactPlannerInput hlipStandingTestInput(
    const vector2_t& cmdLinvelBaseRtWorldEwrtWorldXy) {
  ContactPlannerInput input;
  input.time = 0.0;
  input.posComRtWorldEwrtWorldXy = vector2_t(0.0, 0.0);
  input.proxyLinvelComRtWorldEwrtWorldXy = vector2_t::Zero();
  input.posFeetRtWorldEwrtWorldXy[kContactLeftIndex] =
      vector2_t(0.0, 0.5 * kHlipTestNomPosLfootRtRfootEwrtHeadingY);
  input.posFeetRtWorldEwrtWorldXy[kContactRightIndex] =
      vector2_t(0.0, -0.5 * kHlipTestNomPosLfootRtRfootEwrtHeadingY);
  input.contacts = makeBipedFeetArray(true);
  input.phaseElapsedTime = makeBipedFeetArray(1.0);
  input.cmdLinvelBaseRtWorldEwrtWorldXy = cmdLinvelBaseRtWorldEwrtWorldXy;
  input.committedUntil = input.time;
  return input;
}

}  // namespace ocs2::legged
