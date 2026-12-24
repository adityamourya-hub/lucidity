"""Phase 1: System-1 PPO baseline.

Trains a MaskablePPO policy on LucidityGridEnv-v0 with ActionMaskWrapper
stripping Action 6 (TOGGLE_LUCIDITY), so the learned policy solves the maze
WITHOUT lucidity. Saves checkpoints/baseline/ppo_baseline.zip.

Usage:
    python -m agents.system1_ppo --timesteps 200000
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO

from envs.lucidity_grid import LucidityGridEnv


class ActionMaskWrapper(gym.Wrapper):
    """Strips Action 6 (TOGGLE_LUCIDITY) so the baseline can't use lucidity."""

    def action_masks(self):
        mask = np.array(self.env.action_masks(), copy=True)
        mask[6] = False
        return mask


def make_env(render_mode=None):
    return ActionMaskWrapper(LucidityGridEnv(render_mode=render_mode))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--out", type=str, default="checkpoints/baseline/ppo_baseline.zip")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = make_env()
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=1,
        seed=args.seed,
    )
    model.learn(total_timesteps=args.timesteps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print(f"saved baseline to {out}")


if __name__ == "__main__":
    main()
