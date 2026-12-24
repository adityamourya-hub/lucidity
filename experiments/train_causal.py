"""Phase 5: Causal intervention loop.

Online loop:
  baseline PPO proposes action -> WM predicts next obs
  -> surprise = MSE(pred, actual)
  -> probe triggers: surprise > threshold, every --probe-every steps,
     or agent adjacent to a wall (potential lucidity shortcut)
  -> on probe: snapshot env state, run counterfactual rollouts
       branch A: TOGGLE_LUCIDITY then policy steps
       branch B: no toggle, same policy steps
     compare mean surprise -> if Action 6 reduces surprise,
     "lucidity" is identified as the cause
  -> override policy to use lucidity, shape reward
  -> logs -> analysis/

Usage:
    python -m experiments.train_causal \
        --model checkpoints/baseline/ppo_baseline.zip \
        --wm checkpoints/system2/geometry_wm.pt \
        --episodes 20 --out analysis/
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agents.system1_ppo import ActionMaskWrapper
from agents.system2_wm import load as load_wm
from envs.lucidity_grid import GRID, LucidityGridEnv, MOVES, TOGGLE_COST, WALLS


def inner(env):
    return env.env if isinstance(env, ActionMaskWrapper) else env


def snapshot(env):
    e = inner(env)
    return (e._agent, e._lucid, e._battery, e._step)


def restore(env, state):
    e = inner(env)
    e._agent, e._lucid, e._battery, e._step = state


def sync(env):
    """Rebuild (obs, info) after a manual env.step outside the wrapper API."""
    e = inner(env)
    return e._obs(), {
        "lucidity_active": e._lucid,
        "battery": e._battery,
        "agent_pos": e._agent,
    }


def wm_mse(wm, obs, action, next_obs):
    with torch.no_grad():
        pred = wm(torch.tensor(obs, dtype=torch.float32).unsqueeze(0),
                  torch.tensor([action])).squeeze(0).numpy()
    return float(np.mean((pred - next_obs) ** 2))


def adjacent_to_wall(env):
    e = inner(env)
    if e._lucid:
        return False
    x, y = e._agent
    for dx, dy in MOVES.values():
        nx, ny = x + dx, y + dy
        if 0 <= nx < GRID and 0 <= ny < GRID and WALLS[ny, nx]:
            return True
    return False


def verify_rollout(model, wm, env, obs, info, args, ep_ret):
    """Run up to verify_steps policy actions from the current state.
    Returns (mean_surprise, end_obs, end_info, ret_delta, terminated,
             truncated, log_entries)."""
    surprises, entries = [], []
    ret = 0.0
    terminated = truncated = False
    for _ in range(args.verify_steps):
        action, _ = model.predict(obs, deterministic=True,
                                  action_masks=env.action_masks())
        action = int(action)
        next_obs, reward, terminated, truncated, info = env.step(action)
        s = wm_mse(wm, obs, action, next_obs)
        surprises.append(s)
        entries.append((s, action, info["lucidity_active"]))
        ret += reward
        obs = next_obs
        if terminated or truncated:
            break
    return (float(np.mean(surprises)) if surprises else float("nan"),
            obs, info, ret, terminated, truncated, entries)


def run_episode(model, wm, env, args, episode_idx):
    obs, info = env.reset(seed=args.seed + episode_idx)
    info = {"lucidity_active": False, "battery": env.env._battery}
    lucid_confirmed = False
    surprises, actions, lucid_flags = [], [], []
    interventions = []
    ep_ret = 0.0
    cooldown = 0
    terminated = truncated = False
    step_i = 0

    while not (terminated or truncated):
        step_i += 1
        # --- System-1 proposes (action mask strips Action 6) ---
        action, _ = model.predict(obs, deterministic=True,
                                  action_masks=env.action_masks())
        action = int(action)

        # --- WM rollout & surprise ---
        next_obs, reward, terminated, truncated, info = env.step(action)
        s_val = wm_mse(wm, obs, action, next_obs)
        surprises.append(s_val)
        actions.append(action)
        lucid_flags.append(bool(info["lucidity_active"]))
        ep_ret += reward
        obs = next_obs

        # --- probe triggers ---
        surprise_hit = s_val > args.surprise_threshold
        scheduled = args.probe_every > 0 and step_i % args.probe_every == 0
        near_wall = adjacent_to_wall(env)
        can_toggle = info["battery"] >= TOGGLE_COST
        probing = (surprise_hit or scheduled or near_wall) \
            and can_toggle and cooldown <= 0 \
            and not info["lucidity_active"]

        if probing and not (terminated or truncated):
            saved_obs, saved_state = obs, snapshot(env)

            # branch A: toggle lucidity, then policy rollout
            env.step(6)
            obs_a, info_a = sync(env)
            s_a, end_a, info_a2, ret_a, term_a, trunc_a, log_a = \
                verify_rollout(model, wm, env, obs_a, info_a, args, ep_ret)

            # branch B: restore, no toggle, same policy rollout
            restore(env, saved_state)
            s_b, end_b, info_b, ret_b, term_b, trunc_b, log_b = \
                verify_rollout(model, wm, env, saved_obs, info, args, ep_ret)

            delta = s_a - s_b
            confirmed = bool(np.isfinite(delta) and delta < 0)
            mode_shift = bool(np.isfinite(delta)
                              and abs(delta) > args.mode_shift_eps)
            interventions.append({
                "episode": episode_idx,
                "step": step_i,
                "trigger": ("surprise" if surprise_hit else
                            "schedule" if scheduled else "near_wall"),
                "surprise_toggle": s_a,
                "surprise_no_toggle": s_b,
                "delta": float(delta) if np.isfinite(delta) else None,
                "mode_shift": mode_shift,
                "lucid_active_after": bool(info_a2["lucidity_active"]),
                "confirmed": confirmed,
            })

            if confirmed:
                lucid_confirmed = True
                ep_ret += args.lucidity_bonus  # reward shaping
                # keep branch A: replay toggle + verify rollout deterministically
                env.step(6)
                obs, info = sync(env)
                _, _, _, _, terminated, truncated, log_a2 = \
                    verify_rollout(model, wm, env, obs, info, args, ep_ret)
                ep_ret += ret_a
                for s, a_, l_ in log_a2:
                    surprises.append(s)
                    actions.append(a_)
                    lucid_flags.append(l_)
                obs, info = sync(env)
                print(f"[ep {episode_idx} step {step_i}] LUCIDITY CONFIRMED "
                      f"(surprise toggle={s_a:.4f} vs no-toggle={s_b:.4f})")
            else:
                # keep branch B (already the live env state)
                ep_ret += ret_b
                for s, a_, l_ in log_b:
                    surprises.append(s)
                    actions.append(a_)
                    lucid_flags.append(l_)
                obs, info = end_b, info_b
                terminated, truncated = term_b, trunc_b
            cooldown = args.cooldown
        else:
            cooldown = max(0, cooldown - 1)

        # --- override: keep lucidity engaged once confirmed ---
        if lucid_confirmed and not (terminated or truncated) \
                and not info["lucidity_active"] \
                and info["battery"] >= TOGGLE_COST and cooldown <= 0:
            env.step(6)
            obs, info = sync(env)

    return {
        "surprises": np.asarray(surprises, np.float32),
        "actions": np.asarray(actions, np.int64),
        "lucid": np.asarray(lucid_flags, np.float32),
        "return": float(ep_ret),
        "interventions": interventions,
        "lucidity_confirmed": lucid_confirmed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/baseline/ppo_baseline.zip")
    p.add_argument("--wm", default="checkpoints/system2/geometry_wm.pt")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--surprise-threshold", type=float, default=0.02)
    p.add_argument("--probe-every", type=int, default=3,
                   help="scheduled causal probe interval in steps (0=off)")
    p.add_argument("--verify-steps", type=int, default=5)
    p.add_argument("--cooldown", type=int, default=10)
    p.add_argument("--lucidity-bonus", type=float, default=0.2)
    p.add_argument("--mode-shift-eps", type=float, default=0.0005,
                   help="|delta surprise| counted as a dynamical mode shift")
    p.add_argument("--out", default="analysis")
    args = p.parse_args()

    from sb3_contrib import MaskablePPO
    env = ActionMaskWrapper(LucidityGridEnv())
    model = MaskablePPO.load(args.model, env=env)
    wm = load_wm(args.wm)
    wm.eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_surprises, hypotheses, returns = [], [], []
    t0 = time.time()
    for ep in range(args.episodes):
        res = run_episode(model, wm, env, args, ep)
        all_surprises.append(res["surprises"])
        hypotheses.extend(res["interventions"])
        returns.append(res["return"])
        if res["interventions"]:
            n_conf = sum(1 for h in res["interventions"] if h["confirmed"])
            print(f"[ep {ep}] probes={len(res['interventions'])} "
                  f"confirmed={n_conf} lucid={res['lucidity_confirmed']} "
                  f"ret={res['return']:.2f}")

    maxlen = max(len(s) for s in all_surprises)
    S = np.full((len(all_surprises), maxlen), np.nan)
    for i, s in enumerate(all_surprises):
        S[i, :len(s)] = s
    np.savez_compressed(out / "surprise.npz", surprises=S,
                        threshold=args.surprise_threshold)

    with open(out / "hypotheses.jsonl", "w") as f:
        for h in hypotheses:
            f.write(json.dumps(h) + "\n")

    confirmed = [h for h in hypotheses if h["confirmed"]]
    summary = {
        "episodes": args.episodes,
        "mean_surprise": float(np.nanmean(S)),
        "surprise_std": float(np.nanstd(S)),
        "mean_return": float(np.mean(returns)),
        "n_probes": len(hypotheses),
        "n_confirmed": len(confirmed),
        "n_mode_shifts": sum(1 for h in hypotheses if h.get("mode_shift")),
        "mean_delta": float(np.mean([h["delta"] for h in hypotheses
                                     if h["delta"] is not None]))
        if hypotheses else None,
        "lucidity_identified": len(confirmed) > 0,
        "elapsed_sec": time.time() - t0,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
