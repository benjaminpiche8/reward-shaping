import numpy as np


def argmax_random(q_values, rng):
    """argmax that breaks ties randomly (important early on, when Q = 0)."""
    return int(rng.choice(np.flatnonzero(q_values == q_values.max())))


def train_q_learning(env, n_episodes=2000, alpha=0.1, gamma=0.99,
                     epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=0):
    """
    Tabular Q-learning.
    Returns the Q-table and a dict of histories, one value per episode:
      - "return" : sum of received rewards (depends on the reward used)
      - "goals"  : number of goals reached (comparable across experiments)
      - "length" : number of steps in the episode
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = epsilon_start
    history = {"return": [], "goals": [], "length": []}

    for episode in range(n_episodes):
        obs, _ = env.reset()
        terminated = truncated = False
        total_reward = 0.0

        while not (terminated or truncated):
            # epsilon-greedy: explore randomly with probability epsilon
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = argmax_random(Q[obs], rng)

            next_obs, reward, terminated, truncated, _ = env.step(action)

            target = reward + gamma * np.max(Q[next_obs]) * (not terminated)
            Q[obs, action] += alpha * (target - Q[obs, action])

            obs = next_obs
            total_reward += reward

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        history["return"].append(total_reward)
        history["goals"].append(env.next_goal)
        history["length"].append(env.t)

    return Q, history
