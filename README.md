# Lucidity

System-1 / System-2 RL pipeline on a MiniGrid-like maze with a hidden
"lucidity" mechanic (walk-through-walls + battery).

## Pipeline

| Phase | Component | Entry point |
|-------|-----------|-------------|
| 1 | PPO baseline (Action 6 stripped) | `python -m agents.system1_ppo` |
| 2 | Environment `LucidityGridEnv-v0` | `envs/lucidity_grid.py` |
| 3 | Rollout collection | `python -m experiments.collect_data` |
| 4 | World models + Shaiva regularizers | `python -m agents.system2_wm` |
| 5 | Causal intervention loop | `python -m experiments.train_causal` |

## Quick start

```bash
pip install -r requirements.txt

# 1+2: train baseline (solves maze WITHOUT lucidity)
python -m agents.system1_ppo --timesteps 200000

# 3: collect rollouts. --toggle-prob/--shortcut-prob inject lucidity
#    transitions so the world model can represent both dynamical modes
#    (battery in the obs is the observable mode signal).
python -m experiments.collect_data --episodes 400 \
    --toggle-prob 0.08 --shortcut-prob 0.5 \
    --out data/rollouts_lucid.npz

# 4: train world models
python -m agents.system2_wm --arch geometry --data data/rollouts_lucid.npz \
    --epochs 40 --out checkpoints/system2/geometry_wm.pt
python -m agents.system2_wm --arch transformer --data data/rollouts_lucid.npz \
    --epochs 40 --out checkpoints/system2/transformer_wm.pt

# 5: causal loop — surprise -> counterfactual Action-6 test -> logs
python -m experiments.train_causal --episodes 20 \
    --wm checkpoints/system2/geometry_wm.pt
```

Outputs: `checkpoints/baseline/`, `checkpoints/system2/`, `data/*.npz`,
`analysis/` (`surprise.npz`, `hypotheses.jsonl`, `summary.json`).

## Notes

- `ActionMaskWrapper` strips Action 6 (`TOGGLE_LUCIDITY`) from the action
  mask so the baseline provably solves the maze without lucidity. At eval
  time `predict(..., action_masks=env.action_masks())` must be used —
  `predict` does not apply masks on its own.
- The causal loop probes on (a) surprise > threshold, (b) every
  `--probe-every` steps, (c) adjacency to a wall. Each probe runs two
  counterfactual rollouts from the same snapshot — with and without
  Action 6 — and compares mean WM surprise. `confirmed` (delta < 0) triggers
  the policy override + reward bonus; `mode_shift` flags any large
  |delta| as evidence action 6 changed the dynamical regime.
- Whether `lucidity_identified` fires depends on WM coverage: the WM must
  predict lucid-mode transitions at least as well as nominal ones. Train it
  on toggle-augmented rollouts (`--toggle-prob`, `--shortcut-prob`).
