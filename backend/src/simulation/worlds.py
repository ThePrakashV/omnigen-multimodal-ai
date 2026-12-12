"""The three software simulations (Phase 35A). Seeded: same settings, same result.

Each function returns (metrics, series, table):
  metrics  name -> number
  series   {"label": ..., "points": [...]} for the chart, at most 100 points
  table    rows for the ML Lab, at most MAX_ROWS
"""

import heapq
import math
from collections import deque

import numpy as np

from src.simulation.limits import Budget
from src.simulation.spec import Bandit, Gridworld, Queue

MAX_POINTS = 100
MAX_ROWS = 1000


def sample(values: list, limit: int) -> list:
    """Evenly spaced items, always including the last one."""
    if len(values) <= limit:
        return values
    return [values[round(i * (len(values) - 1) / (limit - 1))] for i in range(limit)]


# ---------- gridworld (reinforcement learning) ----------

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


def _shortest(walls: set, size: int) -> int | None:
    start, goal = (0, 0), (size - 1, size - 1)
    seen, todo = {start}, deque([(start, 0)])
    while todo:
        (row, col), length = todo.popleft()
        if (row, col) == goal:
            return length
        for dr, dc in MOVES:
            nxt = (row + dr, col + dc)
            if (0 <= nxt[0] < size and 0 <= nxt[1] < size
                    and nxt not in walls and nxt not in seen):
                seen.add(nxt)
                todo.append((nxt, length + 1))
    return None


def make_walls(size: int, fraction: float, rng) -> tuple[set, int]:
    """Random walls that still leave a way to the goal, and the shortest way's length."""
    free = [(r, c) for r in range(size) for c in range(size)
            if (r, c) not in ((0, 0), (size - 1, size - 1))]
    count = int(fraction * size * size)
    for _ in range(100):
        picked = rng.choice(len(free), size=min(count, len(free)), replace=False)
        walls = {free[i] for i in picked}
        length = _shortest(walls, size)
        if length is not None:
            return walls, length
    return set(), 2 * (size - 1)


def gridworld(config: Gridworld, seed: int, budget: Budget):
    rng = np.random.default_rng(seed)
    size = config.size
    walls, optimal = make_walls(size, config.wall_fraction, rng)
    goal = (size - 1, size - 1)
    q = np.zeros((size, size, 4))
    most = 4 * size * size

    def move(state, action):
        dr, dc = MOVES[action]
        nxt = (state[0] + dr, state[1] + dc)
        if not (0 <= nxt[0] < size and 0 <= nxt[1] < size) or nxt in walls:
            return state
        return nxt

    def greedy(state):
        row = q[state]
        return int(rng.choice(np.flatnonzero(row == row.max())))

    rows = []
    for episode in range(config.episodes):
        state, total, length = (0, 0), 0.0, 0
        # Exploration fades to nothing over the training
        epsilon = config.epsilon * (1 - episode / config.episodes)
        while state != goal and length < most:
            budget.tick()
            action = int(rng.integers(4)) if rng.random() < epsilon else greedy(state)
            taken = int(rng.integers(4)) if rng.random() < config.slip else action
            nxt = move(state, taken)
            reward = 10.0 if nxt == goal else -0.1
            future = 0.0 if nxt == goal else q[nxt].max()
            q[state][action] += config.alpha * (reward + config.gamma * future - q[state][action])
            state, total, length = nxt, total + reward, length + 1
        rows.append({"episode": episode + 1, "epsilon": round(epsilon, 4), "steps": length,
                     "reward": round(total, 2), "reached_goal": int(state == goal)})

    # Behaviour test: follow what was learned, without exploring or slipping
    state, length = (0, 0), 0
    while state != goal and length < most:
        budget.tick()
        state, length = move(state, greedy(state)), length + 1
    last = rows[-max(1, len(rows) // 10):]
    metrics = {
        "success_rate": sum(r["reached_goal"] for r in last) / len(last),
        "reaches_goal": float(state == goal),
        "path_length": float(length),
        "optimal_length": float(optimal),
    }
    series = {"label": "Reward per episode",
              "points": sample([r["reward"] for r in rows], MAX_POINTS)}
    return metrics, series, sample(rows, MAX_ROWS)


# ---------- multi-armed bandit ----------

def bandit(config: Bandit, seed: int, budget: Budget):
    rng = np.random.default_rng(seed)
    arms = np.array(config.arms)
    n = len(arms)
    best = float(arms.max())
    counts, wins = np.zeros(n), np.zeros(n)
    regret, total, best_pulls = 0.0, 0, 0
    rows, curve = [], []
    for step in range(config.pulls):
        budget.tick()
        if config.strategy == "random":
            arm = int(rng.integers(n))
        elif config.strategy == "thompson":
            arm = int(np.argmax(rng.beta(wins + 1, counts - wins + 1)))
        elif (counts == 0).any():
            arm = int(np.argmax(counts == 0))  # try every arm once
        elif config.strategy == "ucb1":
            arm = int(np.argmax(wins / counts + np.sqrt(2 * math.log(step) / counts)))
        elif rng.random() < config.epsilon:
            arm = int(rng.integers(n))
        else:
            arm = int(np.argmax(wins / counts))
        reward = int(rng.random() < arms[arm])
        counts[arm] += 1
        wins[arm] += reward
        total += reward
        regret += best - float(arms[arm])
        best_pulls += int(arms[arm] == best)
        curve.append(round(regret, 3))
        rows.append({"step": step + 1, "arm": arm, "reward": reward,
                     "regret": round(regret, 3)})
    metrics = {
        "mean_reward": total / config.pulls,
        "regret": regret,
        "best_arm_share": best_pulls / config.pulls,
    }
    series = {"label": "Total regret", "points": sample(curve, MAX_POINTS)}
    return metrics, series, sample(rows, MAX_ROWS)


# ---------- queue (servers under load) ----------

def queue(config: Queue, seed: int, budget: Budget):
    rng = np.random.default_rng(seed)
    busy: list[float] = []  # finish times of the busy servers
    waiting: deque[float] = deque()  # arrival times
    waits, rows, lengths = [], [], []
    arrived = dropped = 0
    work = 0.0
    now = 0.0

    def start(at: float, came: float) -> None:
        nonlocal work
        need = float(rng.exponential(1 / config.service_rate))
        heapq.heappush(busy, at + need)
        # Only the part inside the simulated time counts as use
        work += max(0.0, min(at + need, config.duration) - at)
        waits.append(at - came)

    next_arrival = float(rng.exponential(1 / config.arrival_rate))
    while True:
        finish = busy[0] if busy else math.inf
        now = min(next_arrival, finish)
        if now > config.duration:
            break
        budget.tick()
        if finish <= next_arrival:
            heapq.heappop(busy)
            if waiting:
                start(now, waiting.popleft())
        else:
            arrived += 1
            if len(busy) < config.servers:
                start(now, now)
            elif len(waiting) < config.capacity:
                waiting.append(now)
            else:
                dropped += 1
            next_arrival = now + float(rng.exponential(1 / config.arrival_rate))
        lengths.append(len(waiting))
        rows.append({"time": round(now, 3), "waiting": len(waiting), "busy": len(busy),
                     "dropped_so_far": dropped})
    metrics = {
        "mean_wait": float(np.mean(waits)) if waits else 0.0,
        "p95_wait": float(np.percentile(waits, 95)) if waits else 0.0,
        "utilisation": work / (config.servers * config.duration),
        "dropped_share": dropped / arrived if arrived else 0.0,
        "served": float(len(waits)),
    }
    series = {"label": "Requests waiting", "points": sample(lengths, MAX_POINTS)}
    return metrics, series, sample(rows, MAX_ROWS)


WORLDS = {"gridworld": gridworld, "bandit": bandit, "queue": queue}