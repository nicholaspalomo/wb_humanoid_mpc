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


"""Tests of what the training binaries share: the workspace paths and the PPO command line and metrics."""

import argparse
import os

# JAX picks its platform when it is first imported, so the tests pin it to the CPU before the imports below.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# pylint: disable=wrong-import-position  # JAX_PLATFORMS is set above, before JAX is imported.
import unittest
from unittest import mock

from legged_learning.training import ppo_runner
from legged_learning.training import workspace_paths

# pylint: enable=wrong-import-position


class ResolveWorkspacePathTest(unittest.TestCase):
    def test_an_absolute_path_is_kept(self) -> None:
        with mock.patch.dict(os.environ, {"BUILD_WORKSPACE_DIRECTORY": "/ws"}):
            self.assertEqual(
                workspace_paths.resolve_workspace_path("/data/out.pkl"),
                "/data/out.pkl",
            )

    def test_a_relative_path_is_under_the_workspace_of_bazel_run(self) -> None:
        with mock.patch.dict(os.environ, {"BUILD_WORKSPACE_DIRECTORY": "/ws"}):
            self.assertEqual(
                workspace_paths.resolve_workspace_path("checkpoints/a.pkl"),
                "/ws/checkpoints/a.pkl",
            )

    def test_without_bazel_run_it_is_under_the_working_directory(
        self,
    ) -> None:
        environment = dict(os.environ)
        environment.pop("BUILD_WORKSPACE_DIRECTORY", None)
        with mock.patch.dict(os.environ, environment, clear=True):
            self.assertEqual(
                workspace_paths.resolve_workspace_path("a.pkl"),
                os.path.join(os.path.abspath("."), "a.pkl"),
            )


class PpoRunnerTest(unittest.TestCase):
    def test_the_flags_take_the_binarys_defaults(self) -> None:
        parser = argparse.ArgumentParser()
        ppo_runner.add_ppo_flags(
            parser,
            default_total_timesteps=50_000,
            default_episode_length=200,
            default_output_dir="renders",
        )
        args = parser.parse_args(["--num_envs=8"])
        self.assertEqual(args.num_envs, 8)
        self.assertEqual(args.total_timesteps, 50_000)
        self.assertEqual(args.episode_length, 200)
        self.assertEqual(args.output_dir, "renders")
        self.assertEqual(args.num_evals, 10)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertAlmostEqual(args.gamma, 0.99)

    def test_the_reward_is_the_episode_reward_else_the_reward(self) -> None:
        self.assertEqual(
            ppo_runner.eval_reward_and_loss(
                {
                    "eval/episode_reward": 3.0,
                    "eval/reward": 5.0,
                    "training/total_loss": 0.25,
                }
            ),
            (3.0, 0.25),
        )
        self.assertEqual(
            ppo_runner.eval_reward_and_loss({"eval/reward": 5.0}), (5.0, 0.0)
        )
        self.assertEqual(ppo_runner.eval_reward_and_loss({}), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
