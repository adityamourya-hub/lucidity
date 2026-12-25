# lucidity

A reinforcement-learning testbed for one question: can an agent use a learned world model to discover an action it was never trained to take? It consists of a small maze with a hidden mode, a PPO policy that has that action masked, a world model trained on recorded transitions, and a loop that tests the action by counterfactual rollout.

Status: the pipeline runs end to end. The discovery criterion does not yet distinguish a genuine effect from noise, and no result should be claimed from it. See [Known defects](#known-defects).

## Environment

`LucidityGridEnv` is a fixed 7 x 7 maze with seven actions: four moves, two no-ops and TOGGLE_LUCIDITY. While the mode is active the agent can pass through walls.

| Quantity | Value |
|---|---|
| Observation | 148 floats: wall, goal and agent planes, and battery level |
| Battery | 10.0. Toggling costs 2.0 and the active mode drains 0.1 per step |
| Reward | -0.02 per step, +1.0 at the goal |
| Episode limit | 100 steps |

The mode flag is not observed directly. The battery level reveals it.

## Pipeline

| Stage | Command |
|---|---|
| 1. Policy, action 6 masked | `python -m agents.system1_ppo --timesteps 200000` |
| 2. Record rollouts with injected mode changes | `python -m experiments.collect_data --episodes 400 --toggle-prob 0.08 --shortcut-prob 0.5 --out data/rollouts_lucid.npz` |
| 3. World model | `python -m agents.system2_wm --arch geometry --data data/rollouts_lucid.npz --epochs 40 --out checkpoints/system2/geometry_wm.pt` |
| 4. Intervention loop | `python -m experiments.train_causal --episodes 20 --wm checkpoints/system2/geometry_wm.pt` |

    pip install -r requirements.txt

`--arch transformer` selects the alternative world model. Outputs go to `checkpoints/`, `data/` and `analysis/`, which are not tracked. There is no automated test suite.

In stage 4 the policy acts while the world model scores each transition by mean squared prediction error. A probe is triggered by high error, by a schedule or next to a wall. It snapshots the environment, runs the policy for a few steps with and without the toggle, and compares mean error. If the toggled branch has the lower error, the hypothesis is recorded as confirmed, the branch is kept, a reward bonus is added and the policy is overridden to stay in the mode.

Prediction masks must be passed explicitly: `predict(obs, action_masks=env.action_masks())`. MaskablePPO does not apply them on its own.

## Known defects

- **The confirmation test accepts noise.** Any negative difference in error counts, with no margin or repetition, and one confirmation sets `lucidity_identified`. In a check with a 20,000-step policy that never solved the maze and a world model trained for five epochs, all 3 probes were confirmed. Lower prediction error also shows only that the model fits that branch better, not that the action is useful.
- **The maze offers no shortcut.** The shortest path from start to goal is 7 moves with walls and 7 through them, so the hidden mode cannot improve return.
- **The equivariance regularizer has no effect.** It compares spatial means before and after a 90-degree rotation. Those are equal by definition, so the loss and its gradient are zero up to rounding.
- **The world model has already seen the action.** Stage 2 injects toggles into its training data. The policy has not taken the action, but the system as a whole is not discovering an unseen one.
- `symplectic_init` performs orthogonal initialization. The result is not symplectic in general.
- The module comment gives an observation size of 150. The implemented size is 148.

A meaningful experiment would need a maze in which the mode shortens the path, a test with a null distribution, and comparison against random and count-based exploration.

No license file is included.
