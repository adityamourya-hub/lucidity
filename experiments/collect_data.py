"""Phase 3: Data collection.

Rolls out the trained baseline PPO (Action 6 stripped) and saves transitions
to data/rollouts.npz for world-model training.

Usage:
    python -m experiments.collect_data --episodes 200 \
        --model checkpoints/baseline/ppo_baseline.zip --out data/rollouts.npz
"""

import argparse
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from agents.system1_ppo import ActionMaskWrapper
from envs.lucidity_grid import GRID, MOVES, WALLS, LucidityGridEnv


def collect(model_path, episodes, seed=0, deterministic=True,
            toggle_prob=0.0, shortcut_prob=0.0):
    env = ActionMaskWrapper(LucidityGridEnv())
    model = MaskablePPO.load(model_path, env=env)

    rng = np.random.default_rng(seed)
    states, actions, next_states, rewards, dones = [], [], [], [], []
    lucid, battery = [], []
    episode_returns = []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_ret, steps = 0.0, 0
        while True:
            if toggle_prob > 0 and rng.random() < toggle_prob \
                    and info["battery"] >= 2.0:
                action = 6  # inject TOGGLE_LUCIDITY for WM coverage
            else:
                action, _ = model.predict(obs, deterministic=deterministic,
                                          action_masks=env.action_masks())
            action = int(action)
            # while lucid, sometimes phase through an adjacent wall so the WM
            # sees wall-crossing transitions
            if shortcut_prob > 0 and info["lucidity_active"] \
                    and rng.random() < shortcut_prob:
                x, y = info["agent_pos"]
                wall_moves = [a for a, (dx, dy) in MOVES.items()
                              if 0 <= x + dx < GRID and 0 <= y + dy < GRID
                              and WALLS[y + dy, x + dx]]
                if wall_moves:
                    action = int(rng.choice(wall_moves))
            next_obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            states.append(obs)
            actions.append(int(action))
            next_states.append(next_obs)
            rewards.append(float(reward))
            dones.append(float(done))
            lucid.append(float(info["lucidity_active"]))
            battery.append(float(info["battery"]))
            obs = next_obs
            ep_ret += reward
            steps += 1
            if done:
                break
        episode_returns.append(ep_ret)
        if (ep + 1) % 25 == 0:
            print(f"ep {ep+1}/{episodes} return={ep_ret:.2f} steps={steps}")

    data = {
        "states": np.asarray(states, np.float32),
        "actions": np.asarray(actions, np.int64),
        "next_states": np.asarray(next_states, np.float32),
        "rewards": np.asarray(rewards, np.float32),
        "dones": np.asarray(dones, np.float32),
        "lucidity_active": np.asarray(lucid, np.float32),
        "battery": np.asarray(battery, np.float32),
        "episode_returns": np.asarray(episode_returns, np.float32),
    }
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="checkpoints/baseline/ppo_baseline.zip")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", type=str, default="data/rollouts.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--toggle-prob", type=float, default=0.0,
                   help="prob. of injecting action 6 per step (WM coverage)")
    p.add_argument("--shortcut-prob", type=float, default=0.0,
                   help="prob. of moving through a wall while lucid")
    args = p.parse_args()

    data = collect(args.model, args.episodes, args.seed,
                   toggle_prob=args.toggle_prob,
                   shortcut_prob=args.shortcut_prob)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print(f"saved {len(data['states'])} transitions -> {out}")
    print(f"mean episode return: {data['episode_returns'].mean():.3f}")


if __name__ == "__main__":
    main()
