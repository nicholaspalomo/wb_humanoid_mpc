# Copyright (c) 2026, Nicholas Palomo. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""What the viewer's tests share besides messages: polling, the bus of a test process and the shipped robots' URDFs."""

from collections.abc import Callable
import os
import time

import robot_ipc

# The node the tests' publisher bus runs as.
PUBLISHER = "viz"
# The root of the runfiles tree, which the robot descriptions are data of.
RUNFILES_ROOT = os.path.join(os.environ.get("TEST_SRCDIR", ""), "_main")
# The URDF of every robot, relative to RUNFILES_ROOT (BUILD.bazel's _ROBOT_DESCRIPTIONS are their data).
# LINT.IfChange(shipped_urdfs)
SHIPPED_URDFS = (
    "robot_models/anybotics_anymal_b/anymal_b_description/urdf/anymal_b.urdf",
    "robot_models/anybotics_anymal_c_wheels/anymal_c_wheels_description/urdf/anymal_c_wheels.urdf",
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf",
    "robot_models/engineai_sa01/engineai_sa01_description/urdf/zq_sa01.urdf",
    "robot_models/limx_tron1/tron1_description/urdf/tron1.urdf",
    "robot_models/unitree_g1/g1_description/urdf/g1_29dof.urdf",
    "robot_models/unitree_r1/unitree_r1_description/urdf/R1.urdf",
)
# LINT.ThenChange(//legged_nmpc/legged_rerun_viewer/BUILD.bazel:robot_descriptions)
# How often wait_for() checks its condition [s].
_POLL_PERIOD_S = 0.01


def wait_for(condition: Callable[[], bool], timeout: float) -> bool:
    """Returns whether `condition` holds within `timeout` seconds, checking it every 10 ms."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(_POLL_PERIOD_S)
    return condition()


def isolated_network() -> robot_ipc.NetworkConfig:
    """Returns this test process's own domain (robot_ipc.isolated_test_network()) with the PUBLISHER node."""
    return robot_ipc.isolated_test_network([PUBLISHER])


class ManualClock:
    """A clock that only moves when the test sets `now`.

    Args:
        start: The first time [s].
    """

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now
