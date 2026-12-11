import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .qlearning import argmax_random


def draw_grid(ax, env, agent_pos, next_goal, title):
    """Draw the grid, the goals and the agent."""
    ax.clear()
    ax.set_xlim(0, env.size)
    ax.set_ylim(env.size, 0)
    ax.set_aspect("equal")
    ax.set_xticks(range(env.size + 1))
    ax.set_yticks(range(env.size + 1))
    ax.grid(True)
    ax.tick_params(labelbottom=False, labelleft=False)
    for i, (row, col) in enumerate(env.goals):
        color = "lightgray" if i < next_goal else "tab:green"
        ax.add_patch(plt.Rectangle((col, row), 1, 1, color=color))
        ax.text(col + 0.5, row + 0.5, str(i + 1), ha="center", va="center", fontsize=14)
    ax.add_patch(plt.Circle((agent_pos[1] + 0.5, agent_pos[0] + 0.5), 0.3, color="tab:red"))
    ax.set_title(title)


def plot_learning(histories, window=50):
    """Plot moving-average learning curves. `histories` = {"name": history, ...}."""
    keys = [("goals", "Goals reached"), ("length", "Episode length (steps)"),
            ("return", "Return (sum of rewards)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    for ax, (key, title) in zip(axes, keys):
        for name, history in histories.items():
            smooth = np.convolve(history[key], np.ones(window) / window, mode="valid")
            ax.plot(smooth, label=name)
        ax.set_title(title)
        ax.set_xlabel("episode")
    axes[0].legend()
    plt.tight_layout()
    plt.show()


def record_episode(env, Q, epsilon=0.0, seed=0):
    """Play one episode with the Q-table. Returns a list of (position, next goal, cumulative score)."""
    rng = np.random.default_rng(seed)
    env.reset()
    score = 0.0
    states = [(env.agent, env.next_goal, score)]
    done = False
    while not done:
        obs = env._get_obs()
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        else:
            action = argmax_random(Q[obs], rng)
        _, reward, terminated, truncated, _ = env.step(action)
        score += reward
        states.append((env.agent, env.next_goal, score))
        done = terminated or truncated
    return states


def show_greedy_episode(env, Q):
    """Play one episode without exploration, display the final grid and print a summary."""
    record_episode(env, Q)
    env.render()
    print("steps :", env.t, "| goals reached :", env.next_goal)


def animate_episode(env, states, interval=400, save_gif=None):
    """Animate recorded states. End a notebook cell with this call to display the video."""
    from IPython.display import HTML

    fig, ax = plt.subplots(figsize=(4, 4.3))

    def draw(i):
        agent_pos, next_goal, score = states[i]
        draw_grid(ax, env, agent_pos, next_goal,
                  f"step {i} | goals reached: {next_goal}/{env.n_goals} | score: {score:.1f}")

    anim = FuncAnimation(fig, draw, frames=len(states), interval=interval, repeat=False)
    plt.close(fig)
    if save_gif:
        anim.save(save_gif, writer=PillowWriter(fps=1000 / interval))
    return HTML(anim.to_jshtml())


def plot_potential(env, next_goals=(0, 1)):
    fig, axes = plt.subplots(1, len(next_goals), figsize=(5 * len(next_goals), 4))
    for ax, k in zip(np.atleast_1d(axes), next_goals):
        phi = np.array([[env.potential((r, c), k) for c in range(env.size)] for r in range(env.size)])
        im = ax.imshow(phi, cmap="viridis")
        for i, (row, col) in enumerate(env.goals[k:], start=k):
            ax.text(col, row, str(i + 1), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"phi(x) when heading to goal {k + 1}")
        fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()



def plot_policy(env, Q, next_goal=0, states=None, title=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    leg_start = env.start if next_goal == 0 else env.goals[next_goal - 1]
    draw_grid(ax, env, leg_start, next_goal, title)
    best = Q >= Q.max(axis=1, keepdims=True) - 1e-6
    x, y, u, v = [], [], [], []
    for row in range(env.size):
        for col in range(env.size):
            if (row, col) == env.goals[next_goal]:
                continue
            s = (next_goal * env.size + row) * env.size + col
            for a in np.flatnonzero(best[s]):
                d_row, d_col = env.moves[a]
                x.append(col + 0.5); y.append(row + 0.5); u.append(0.4 * d_col); v.append(0.4 * d_row)
    ax.quiver(x, y, u, v, angles="xy", scale_units="xy", scale=1, color="tab:blue", width=0.004)
    if states is not None:
        route = [pos for pos, k, _ in states if k == next_goal]
        if states[-1][1] > next_goal:
            route.append(env.goals[next_goal])
        ax.plot([c + 0.5 for _, c in route], [r + 0.5 for r, _ in route], color="tab:red", lw=3, alpha=0.6)
    plt.show()
