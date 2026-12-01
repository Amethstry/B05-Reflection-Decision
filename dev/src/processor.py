"""
B05 processor baseline v2 — discrete non-convex optimization.

Strategy:
  norethink : Hungarian assignment + greedy fill (milliseconds, single-shot)
  rethink   : Hungarian+greedy init -> Tabu Search refinement
              (escape local optima via tabu list + aspiration criterion)

Objective (maximize expected destroyed blue value):
  blue j survival s[j] = prod(1 - P[i][j]) over attackers i
  destroyed = sum(v[j] * (1 - s[j]))

Move delta (unit i: j_old -> j_new), derived from the objective:
  add   term: +v[j_new] * s[j_new] * P[i][j_new]
  remove term: -v[j_old] * s[j_old] * P[i][j_old] / (1 - P[i][j_old])
Both are O(1); the full rows x cols delta matrix is vectorized with numpy,
so scene2 (500 x 300 = 150k candidate moves) costs ~1ms per iteration.
"""

import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

# Graceful fallback if processor_runtime is not yet merged / importable.
try:
    from processor_runtime import RunContext  # noqa: F401
    _RUNTIME_AVAILABLE = True
except Exception:
    _RUNTIME_AVAILABLE = False

_EPS = 1e-9  # numerical guard: keep (1 - p) away from 0


# ──────────────────────────────────────────────────────────────────────
# Objective helpers
# ──────────────────────────────────────────────────────────────────────

def _destroyed_value(result, P, v):
    """Blue-side expected destroyed value, computed from scratch. Higher is better."""
    rows, cols = P.shape
    attackers = {j: [] for j in range(cols)}
    for i, j in enumerate(result):
        attackers[j].append(i)
    destroyed = 0.0
    for j in range(cols):
        survival = 1.0
        for i in attackers[j]:
            survival *= (1.0 - P[i, j])
        destroyed += v[j] * (1.0 - survival)
    return destroyed


def _hungarian_plus(P, v):
    """1-to-1 Hungarian assignment on P*v, greedy fallback for remaining rows."""
    rows, cols = P.shape
    scores = P * v[np.newaxis, :]
    row_ind, col_ind = linear_sum_assignment(-scores)

    result = [0] * rows
    assigned = set()
    for r, c in zip(row_ind, col_ind):
        result[int(r)] = int(c)
        assigned.add(int(r))

    for i in range(rows):
        if i not in assigned:
            result[i] = int(np.argmax(scores[i]))
    return result


# ──────────────────────────────────────────────────────────────────────
# Incremental objective (cached survival -> fast move evaluation)
# ──────────────────────────────────────────────────────────────────────

class _IncrementalObjective:
    """Caches per-target survival products; supports O(cols) delta rows."""

    def __init__(self, P, v, result):
        self.P = P
        self.v = v
        self.survival = np.ones(v.shape[0], dtype=np.float64)
        for i, j in enumerate(result):
            self.survival[j] *= (1.0 - P[i, j])

    def destroyed(self):
        return float(np.dot(self.v, 1.0 - self.survival))

    def apply(self, i, j_old, j_new):
        p_old = min(self.P[i, j_old], 1.0 - _EPS)
        self.survival[j_old] /= (1.0 - p_old)   # remove attacker i
        self.survival[j_new] *= (1.0 - self.P[i, j_new])  # add attacker i

    def rebuild(self, result):
        """Recompute survival from scratch (kills numerical drift)."""
        self.survival.fill(1.0)
        for i, j in enumerate(result):
            self.survival[j] *= (1.0 - self.P[i, j])


# ──────────────────────────────────────────────────────────────────────
# Tabu search
# ──────────────────────────────────────────────────────────────────────

def _tabu_search(result, P, v, time_budget=5.0, tenure=15,
                 stall_limit=400, max_iter=200000):
    """
    Best-admissible-move tabu search over single-unit target swaps.

    A move (i -> j) becomes tabu if target j was recently left by unit i;
    aspiration overrides tabu when the move beats the best-so-far score.
    Worsening moves are allowed (this is what escapes local optima).
    Deterministic: picks the best admissible move each iteration.
    """
    rows, cols = P.shape
    obj = _IncrementalObjective(P, v, result)

    cur = list(result)
    cur_score = obj.destroyed()
    best = list(cur)
    best_score = cur_score

    tabu_until = np.zeros((rows, cols), dtype=np.int64)  # iteration no. until which (i -> j) is forbidden
    rows_idx = np.arange(rows)
    j_old_arr = np.asarray(cur, dtype=np.int64)

    deadline = time.perf_counter() + time_budget
    stall = 0
    it = 0
    while it < max_iter and time.perf_counter() < deadline:
        it += 1

        # Move (i: j_old -> j) total delta = add-gain at j + remove-loss at j_old.
        # The remove-loss only depends on (i, j_old), so it broadcasts over all j.
        add = (obj.v * obj.survival) * P                                  # (rows, cols)
        p_old = np.minimum(P[rows_idx, j_old_arr], 1.0 - _EPS)
        remove = -obj.v[j_old_arr] * obj.survival[j_old_arr] * p_old / (1.0 - p_old)  # (rows,)
        delta = add + remove[:, np.newaxis]
        delta[rows_idx, j_old_arr] = -np.inf                              # self-move forbidden

        # Admissibility: not tabu, OR aspiration (would beat best-so-far).
        aspirate = cur_score + delta > best_score
        admissible = (tabu_until <= it) | aspirate
        masked = np.where(admissible, delta, -np.inf)

        flat = int(np.argmax(masked))
        i_move, j_new = divmod(flat, cols)
        gain = float(masked[i_move, j_new])
        if gain == -np.inf:  # every move tabu and no aspiration
            break

        j_old = cur[i_move]
        obj.apply(i_move, j_old, j_new)
        cur[i_move] = j_new
        j_old_arr[i_move] = j_new
        tabu_until[i_move, j_old] = it + tenure
        cur_score += gain

        if cur_score > best_score + 1e-12:
            best_score = cur_score
            best = cur.copy()
            stall = 0
        else:
            stall += 1
            if stall >= stall_limit:
                break

        if it % 2000 == 0:  # kill floating-point drift
            obj.rebuild(cur)
            cur_score = obj.destroyed()

    return best


# ──────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────

def process(scene, mode):
    """
    Main processor entry.

    Args:
        scene: scene_io.Scene (name, rows, columns, data={"P", "v"}).
        mode:  "norethink" or "rethink" (scene_io.RESULT_DIRS).

    Returns:
        list[int] of length scene.rows, each element in [0, scene.columns).
    """
    P = np.asarray(scene.data["P"], dtype=np.float64)
    v = np.asarray(scene.data["v"], dtype=np.float64)

    if mode == "norethink":
        return _hungarian_plus(P, v)

    # rethink: tabu search with a per-scene time budget (seconds).
    budget = float(os.environ.get("PROCESSOR_RETHINK_BUDGET_S", "5"))
    init = _hungarian_plus(P, v)
    return _tabu_search(init, P, v, time_budget=budget)
