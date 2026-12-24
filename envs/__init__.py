import gymnasium as gym

from envs.lucidity_grid import LucidityGridEnv  # noqa: F401

gym.register(
    id="LucidityGridEnv-v0",
    entry_point="envs.lucidity_grid:LucidityGridEnv",
    max_episode_steps=100,
)
