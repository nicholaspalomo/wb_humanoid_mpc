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


"""What the Brax PPO training binaries share: their command line, their banner, the training call and its metrics.

training/train_ppo.py trains a legged-robot environment and examples/train_cartpole.py the cartpole tutorial; both train
with the hyperparameters of train().
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
import os
from typing import Any

from brax.training.agents.ppo import train as ppo

# The width of the banner's rules.
_BANNER_WIDTH = 70


def add_ppo_flags(
    parser: argparse.ArgumentParser,
    default_total_timesteps: int,
    default_episode_length: int,
    default_output_dir: str,
) -> None:
    """Adds the flags of a training run: the environments, the steps, the evaluations, the optimizer and the output.

    Args:
        parser: The binary's parser; gets --num_envs, --total_timesteps, --num_evals, --episode_length, --lr, --gamma
            and --output_dir.
        default_total_timesteps: The default of --total_timesteps.
        default_episode_length: The default of --episode_length.
        default_output_dir: The default of --output_dir, which resolve_workspace_path() resolves.
    """
    parser.add_argument(
        "--num_envs",
        type=int,
        default=64,
        help="Number of parallel MJX environments",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=default_total_timesteps,
        help="Total environment steps",
    )
    parser.add_argument(
        "--num_evals",
        type=int,
        default=10,
        help="Number of evaluation checkpoints",
    )
    parser.add_argument(
        "--episode_length",
        type=int,
        default=default_episode_length,
        help="Episode step length",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument(
        "--gamma", type=float, default=0.99, help="Discount factor"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_output_dir,
        help="Output directory",
    )


def print_banner(
    title: str, args: argparse.Namespace, notes: Sequence[str] = ()
) -> None:
    """Prints the run's settings (the flags of add_ppo_flags()) under `title`, then each line of `notes`."""
    print("=" * _BANNER_WIDTH)
    print(title)
    print(f"   Parallel Envs:       {args.num_envs}")
    print(f"   Total Timesteps:     {args.total_timesteps:,}")
    print(f"   Evaluation Epochs:   {args.num_evals}")
    print(f"   Episode Length:      {args.episode_length}")
    print(f"   Output Directory:    {os.path.abspath(args.output_dir)}")
    for note in notes:
        print(note)
    print("=" * _BANNER_WIDTH)


def eval_reward_and_loss(metrics: Mapping[str, Any]) -> tuple[float, float]:
    """Returns the evaluation reward and the total training loss of Brax PPO's progress metrics, 0 for either missing.

    The reward is eval/episode_reward, or eval/reward where Brax names it so.
    """
    eval_reward = float(
        metrics.get("eval/episode_reward", metrics.get("eval/reward", 0.0))
    )
    loss = float(metrics.get("training/total_loss", 0.0))
    return eval_reward, loss


def train(
    environment: Any,
    args: argparse.Namespace,
    seed: int,
    progress_fn: Callable[[int, dict[str, float]], None],
) -> tuple[Any, Any, Any]:
    """Trains a policy on `environment` with Brax PPO.

    Args:
        environment: The Brax environment.
        args: The flags of add_ppo_flags().
        seed: The seed of the training run.
        progress_fn: Called with the step count and the metrics after each evaluation.

    Returns:
        ppo.train()'s (make_inference_fn, params, metrics).
    """
    return ppo.train(
        environment=environment,
        num_timesteps=args.total_timesteps,
        num_evals=args.num_evals,
        reward_scaling=1.0,
        episode_length=args.episode_length,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=16,
        num_updates_per_batch=4,
        discounting=args.gamma,
        learning_rate=args.lr,
        entropy_cost=1e-2,
        num_envs=args.num_envs,
        batch_size=32,
        seed=seed,
        progress_fn=progress_fn,
    )
