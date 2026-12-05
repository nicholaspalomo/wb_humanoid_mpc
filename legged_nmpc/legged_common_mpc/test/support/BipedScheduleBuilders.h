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

#include <cstddef>
#include <initializer_list>

#include "ocs2_core/Types.h"
#include "ocs2_core/reference/ModeSchedule.h"

#include "legged_common_mpc/common/BipedFeet.h"
#include "legged_common_mpc/gait/BipedModes.h"

// Mode schedules of the biped's two feet for the schedule tests.

namespace ocs2::legged {

/** Returns the mode number in which exactly the feet `swingingFeet` are out of
 * contact; kBipedModeStance for none. */
inline size_t modeWithSwinging(std::initializer_list<size_t> swingingFeet) {
  BipedFeetArray<bool> flags = makeBipedFeetArray(true);
  for (const size_t foot : swingingFeet) flags[foot] = false;
  return bipedModeOfFootContacts(flags);
}

/** Returns STANCE | `foot` swings [liftOff, touchDown] | STANCE. */
inline ModeSchedule singleSwingSchedule(size_t foot,
                                        scalar_t liftOff,
                                        scalar_t touchDown) {
  return ModeSchedule(
      {liftOff, touchDown},
      {kBipedModeStance, modeWithSwinging({foot}), kBipedModeStance});
}

}  // namespace ocs2::legged
