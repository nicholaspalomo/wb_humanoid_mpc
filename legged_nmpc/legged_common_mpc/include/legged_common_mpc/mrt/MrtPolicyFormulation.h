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
#include "ocs2_mpc/SystemObservation.h"

#include "robot_model/RobotJointAction.h"
#include "robot_model/RobotState.h"

namespace ocs2::legged {

/**
 * The formulation's part of an MRT joint controller's control cycle, which
 * MrtJointControllerCore runs: what the MPC observes of the robot, and how a
 * policy of the formulation's model becomes the MPC joints' action. The
 * controller of each formulation implements it
 * (CentroidalMpcMrtJointController, WBMpcMrtJointController) and passes itself
 * to the core's cycle.
 *
 * Every method runs on the control thread, inside
 * MrtJointControllerCore::computeJointControlAction() (writeMpcObservation()
 * also in startMpcThread()), and must allocate, lock, log and throw nothing.
 */
class MrtPolicyFormulation {
 public:
  virtual ~MrtPolicyFormulation() = default;

  /**
   * Writes the state and the input of the MPC observation of `robotState` into
   * `observation`, whose state and input are sized for the model; the core
   * writes its time and mode.
   */
  virtual void writeMpcObservation(const ::robot::model::RobotState& robotState,
                                   SystemObservation& observation) = 0;

  /**
   * Writes the MPC joints' action of the policy evaluated this cycle, the
   * planned state `mpcPolicyState` and input `mpcPolicyInput`, into
   * `robotJointAction`. The core then writes the other joints.
   */
  virtual void fillPolicyAction(
      const vector_t& mpcPolicyState,
      const vector_t& mpcPolicyInput,
      const ::robot::model::RobotState& robotState,
      ::robot::model::RobotJointAction& robotJointAction) = 0;

  /**
   * Writes the MPC joints' action of WB_MPC before its first policy, the robot
   * held with its weight on the feet measured in contact, into
   * `robotJointAction`. `mpcPolicyState` and `mpcPolicyInput` are the core's
   * policy workspaces, sized for the model, free to write.
   */
  virtual void fillWeightCompensationAction(
      const ::robot::model::RobotState& robotState,
      vector_t& mpcPolicyState,
      vector_t& mpcPolicyInput,
      ::robot::model::RobotJointAction& robotJointAction) = 0;

  /** Forgets whatever the formulation keyed on the observation time, after the
   * clock went back (MrtJointControllerCore's clock check). */
  virtual void onClockRewind() = 0;
};

}  // namespace ocs2::legged
