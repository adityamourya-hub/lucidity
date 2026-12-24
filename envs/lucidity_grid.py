"""LucidityGridEnv-v0: MiniGrid-like 7x7 maze with a hidden "lucidity" mechanic.

Hidden state:
  - lucidity_active (bool): when True, the agent phases through walls.
  - battery (float): resource consumed by toggling lucidity on/off and by
    passive drain while active.

Action space (Discrete(7)):
  0=UP 1=DOWN 2=LEFT 3=RIGHT 4=NOOP 5=NOOP2 6=TOGGLE_LUCIDITY

Observation (Box(150,)):
  [0:49]   wall channel (row-major)
  [49:98]  goal channel
  [98:147] agent channel
  [147]    battery / BATTERY_CAPACITY

info["action_masks"] gives a 7-vector of legal actions for MaskablePPO:
  moves into impassable cells (wall while not lucid, out of bounds) and
  TOGGLE_LUCIDITY when the battery cannot afford it are masked.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

GRID = 7
N_CELLS = GRID * GRID
BATTERY_CAPACITY = 10.0
TOGGLE_COST = 2.0
DRAIN_PER_STEP = 0.1
MAX_STEPS = 100
STEP_PENALTY = -0.02
GOAL_REWARD = 1.0

# row-major; '#'=wall ' '=floor 'S'=start 'G'=goal
MAP = [
    "#######",
    "#S....#",
    "###.###",
    "#.#...#",
    "#.#.#G#",
    "#...#.#",
    "#######",
]

# action -> (dx, dy)
MOVES = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}  # up down left right


def _parse_map():
    walls, goals, start = np.zeros((GRID, GRID), bool), np.zeros((GRID, GRID), bool), None
    for y, row in enumerate(MAP):
        assert len(row) == GRID
        for x, ch in enumerate(row):
            if ch == "#":
                walls[y, x] = True
            elif ch == "G":
                goals[y, x] = True
            elif ch == "S":
                start = (x, y)
    assert start is not None
    return walls, goals, start


WALLS, GOALS, START = _parse_map()


def _bfs_reachable(block_walls=True):
    """BFS from start; returns set of reachable (x,y) cells."""
    seen = {START}
    stack = [START]
    while stack:
        x, y = stack.pop()
        for dx, dy in MOVES.values():
            nx, ny = x + dx, y + dy
            if not (0 <= nx < GRID and 0 <= ny < GRID):
                continue
            if (nx, ny) in seen:
                continue
            if block_walls and WALLS[ny, nx]:
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return seen


def goal_pos():
    ys, xs = np.nonzero(GOALS)
    return int(xs[0]), int(ys[0])


# Sanity: goal reachable without lucidity, and wall cells exist to phase through.
assert goal_pos() in _bfs_reachable(block_walls=True), "goal unreachable without lucidity"
assert WALLS.sum() > GRID * 2, "not enough interior walls for lucidity shortcut"


class LucidityGridEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(self, render_mode=None, max_steps=MAX_STEPS):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.observation_space = spaces.Box(0.0, 1.0, shape=(N_CELLS * 3 + 1,), dtype=np.float32)
        self.action_space = spaces.Discrete(7)
        self._agent = START
        self._lucid = False
        self._battery = BATTERY_CAPACITY
        self._step = 0
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------------ core
    def _obs(self):
        wall = WALLS.reshape(-1).astype(np.float32)
        goal = GOALS.reshape(-1).astype(np.float32)
        agent = np.zeros(N_CELLS, np.float32)
        x, y = self._agent
        agent[y * GRID + x] = 1.0
        return np.concatenate([wall, goal, agent, [self._battery / BATTERY_CAPACITY]]).astype(np.float32)

    def action_masks(self):
        """Legal-action mask for MaskablePPO (sb3-contrib)."""
        x, y = self._agent
        mask = np.zeros(7, dtype=bool)
        mask[4] = mask[5] = True  # noops always legal
        for a, (dx, dy) in MOVES.items():
            nx, ny = x + dx, y + dy
            if not (0 <= nx < GRID and 0 <= ny < GRID):
                continue
            if WALLS[ny, nx] and not self._lucid:
                continue
            mask[a] = True
        mask[6] = self._battery >= TOGGLE_COST  # can toggle on or off
        return mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._agent = START
        self._lucid = False
        self._battery = BATTERY_CAPACITY
        self._step = 0
        obs = self._obs()
        info = {
            "action_masks": self.action_masks(),
            "lucidity_active": self._lucid,
            "battery": self._battery,
            "agent_pos": self._agent,
        }
        return obs, info

    def step(self, action):
        self._step += 1
        reward = STEP_PENALTY
        terminated = truncated = False

        if action in MOVES:
            dx, dy = MOVES[action]
            nx, ny = self._agent[0] + dx, self._agent[1] + dy
            in_bounds = 0 <= nx < GRID and 0 <= ny < GRID
            blocked = in_bounds and WALLS[ny, nx] and not self._lucid
            if in_bounds and not blocked:
                self._agent = (nx, ny)
            # bumping a wall costs nothing extra; noop if out of bounds
        elif action == 6:
            if self._battery >= TOGGLE_COST:
                self._lucid = not self._lucid
                self._battery -= TOGGLE_COST

        if self._lucid:
            self._battery = max(0.0, self._battery - DRAIN_PER_STEP)
            if self._battery <= 0.0:
                self._lucid = False

        gx, gy = goal_pos()
        if self._agent == (gx, gy):
            reward += GOAL_REWARD
            terminated = True
        if self._step >= self.max_steps:
            truncated = True

        obs = self._obs()
        info = {
            "action_masks": self.action_masks(),
            "lucidity_active": self._lucid,
            "battery": self._battery,
            "agent_pos": self._agent,
        }
        return obs, reward, terminated, truncated, info

    # --------------------------------------------------------------- rendering
    def render(self):
        grid = [["." for _ in range(GRID)] for _ in range(GRID)]
        for y in range(GRID):
            for x in range(GRID):
                if WALLS[y, x]:
                    grid[y][x] = "#"
                elif GOALS[y, x]:
                    grid[y][x] = "G"
        ax, ay = self._agent
        grid[ay][ax] = "@" if self._lucid else "A"
        lines = ["".join(r) for r in grid]
        lines.append(f"lucid={'ON' if self._lucid else 'off'} battery={self._battery:.1f} step={self._step}")
        text = "\n".join(lines)
        if self.render_mode == "ansi":
            return text
        print(text)
        return text
