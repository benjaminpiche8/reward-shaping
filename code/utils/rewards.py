from .environment import GridWorld


class GridWorldNaiveShaping(GridWorld):
    """+1 per goal reached, plus a bonus at each step that gets CLOSER to the next goal.
    There is no penalty for moving away from the goal, so the agent can just go in circles to get the bonus."""

    def __init__(self, *args, bonus=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.bonus = bonus

    def compute_reward(self, old_pos, new_pos, goal_reached):
        if goal_reached:
            return 1.0
        target = self.goals[self.next_goal]
        dist = lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1])
        return self.bonus if dist(new_pos) < dist(old_pos) else 0.0


class GridWorldPotentialShaping(GridWorld):
    """+1 per goal reached, plus a potential-based bonus F = gamma * phi(s') - phi(s).
    phi(s) = - (number of steps still needed to reach all the remaining goals)."""

    def __init__(self, *args, gamma=0.99, scale=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma
        self.scale = scale

    def potential(self, pos, next_goal):
        """Minus the remaining distance (0 once all goals are reached)."""
        path = [pos] + self.goals[next_goal:]
        dist = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(path, path[1:]))
        return -self.scale * dist

    def compute_reward(self, old_pos, new_pos, goal_reached):
        reward = 1.0 if goal_reached else 0.0
        old_goal = self.next_goal - int(goal_reached)
        return reward + self.gamma * self.potential(new_pos, self.next_goal) - self.potential(old_pos, old_goal)
