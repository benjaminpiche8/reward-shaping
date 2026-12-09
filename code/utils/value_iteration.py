import numpy as np

from .qlearning import argmax_random


def build_model(env):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    next_state = np.zeros((n_states, n_actions), dtype=int)
    reward = np.zeros((n_states, n_actions))
    done = np.zeros((n_states, n_actions), dtype=bool)
    for k in range(env.n_goals):
        for row in range(env.size):
            for col in range(env.size):
                for a in range(n_actions):
                    env.reset()
                    env.agent, env.next_goal = (row, col), k
                    s = env._get_obs()
                    next_state[s, a], reward[s, a], done[s, a], _, _ = env.step(a)
    return next_state, reward, done


def value_iteration(env, gamma=0.99, tol=1e-10):
    next_state, reward, done = build_model(env)
    V = np.zeros(env.observation_space.n)
    while True:
        Q = reward + gamma * V[next_state] * (~done)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            return Q
        V = V_new


def optimal_actions(Q, tol=1e-6):
    return Q >= Q.max(axis=1, keepdims=True) - tol


def greedy_route(env, Q, seed=0):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset()
    states, actions = [], []
    done = False
    while not done:
        action = argmax_random(Q[obs], rng)
        states.append(obs)
        actions.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return states, actions
