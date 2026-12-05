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

"""PPO training pipeline for MuJoCo Playground legged-robot environments using Google Brax."""

import argparse
import os
import time

from legged_learning.envs import base_env
from legged_learning.training import ppo_runner
from legged_learning.training import workspace_paths


def parse_args() -> argparse.Namespace:
    """The command line of the training run."""
    parser = argparse.ArgumentParser(
        description="Train Legged PPO Policy with Brax and MJX"
    )
    ppo_runner.add_ppo_flags(
        parser,
        default_total_timesteps=100_000,
        default_episode_length=1000,
        default_output_dir="./checkpoints",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = workspace_paths.resolve_workspace_path(args.output_dir)
    ppo_runner.print_banner(
        "Google Brax & MuJoCo MJX Legged PPO Training", args
    )

    # Initialize environment
    config = base_env.LeggedEnvConfig()
    env = base_env.LeggedMpxEnv(config)

    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()

    def progress_callback(num_steps: int, metrics: dict[str, float]) -> None:
        eval_reward, loss_val = ppo_runner.eval_reward_and_loss(metrics)
        print(
            f"Step {num_steps:>6d} | Eval Reward: {eval_reward:>+7.2f} | Loss:"
            f" {loss_val:.4f}"
        )

    print("\nStarting Brax PPO Training Loop...\n")

    make_inference_fn, params, _ = ppo_runner.train(
        env, args, seed=args.seed, progress_fn=progress_callback
    )

    make_inference_fn(
        params
    )  # Builds the policy once: the trained parameters load.
    print(f"\nTraining finished in {time.time() - t_start:.2f}s.")
    print("Brax PPO legged policy trained and ready for inference.")


if __name__ == "__main__":
    main()
