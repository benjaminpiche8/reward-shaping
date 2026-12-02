import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from gymnasium import spaces

from .visualization import draw_grid


class GridWorld(gym.Env):
    """Grid size x size. The agent must reach the n_goals squares in order."""

    def __init__(self, size=5, n_goals=2, max_steps=100, layout_seed=0):
        super().__init__()
        self.size = size
        self.n_goals = n_goals
        self.max_steps = max_steps

        # Starting position and goals
        rng = np.random.default_rng(layout_seed)
        cells = rng.choice(size * size, size=n_goals + 1, replace=False)
        positions = [(int(c // size), int(c % size)) for c in cells]
        self.start = positions[0]
        self.goals = positions[1:]

        # 4 actions: 0 = north, 1 = east, 2 = south, 3 = west
        self.action_space = spaces.Discrete(4)
        self.moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}

        # Observation = (agent position, index of the current goal)
        self.observation_space = spaces.Discrete(size * size * n_goals)

    def _get_obs(self):
        row, col = self.agent
        k = min(self.next_goal, self.n_goals - 1)
        return (k * self.size + row) * self.size + col

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent = self.start
        self.next_goal = 0  
        self.t = 0
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    # REWARD: override this method in a subclass to change the experiment
    # ------------------------------------------------------------------
    def compute_reward(self, old_pos, new_pos, goal_reached):
        """+1 for each goal reached, 0 otherwise (sparse reward)."""
        return 1.0 if goal_reached else 0.0

    def step(self, action):
        d_row, d_col = self.moves[int(action)]
        old_pos = self.agent
        row = min(max(old_pos[0] + d_row, 0), self.size - 1)
        col = min(max(old_pos[1] + d_col, 0), self.size - 1)
        new_pos = (row, col)

        goal_reached = new_pos == self.goals[self.next_goal]
        if goal_reached:
            self.next_goal += 1

        self.agent = new_pos
        self.t += 1

        reward = self.compute_reward(old_pos, new_pos, goal_reached)
        terminated = self.next_goal == self.n_goals
        truncated = self.t >= self.max_steps and not terminated
        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        fig, ax = plt.subplots(figsize=(4, 4))
        draw_grid(ax, self, self.agent, self.next_goal,
                  f"step {self.t} | goals reached: {self.next_goal}/{self.n_goals}")
        plt.show()
