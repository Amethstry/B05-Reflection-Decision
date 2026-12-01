"""
B05 processor baseline.

Strategy:
  norethink : Hungarian assignment + greedy fill (fast, high quality)
  rethink   : Hungarian + greedy initial -> iterative swap improvement (best score)

Scoring model (consistent with scene_io.py semantics):
  Each red unit i targets blue j.  Blue j survival = prod(1 - P[i][j]) over attackers i.
  Destroyed value = sum v[j] * (1 - survival[j]).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from processor_runtime import RunContext  # noqa: F401
    _RUNTIME_AVAILABLE = True
except Exception:
    _RUNTIME_AVAILABLE = False


def _destroyed_value(result, P, v):
    """Blue-side expected destroyed value. Higher is better."""
    rows, cols = P.shape
    attackers_by_blue = {j: [] for j in range(cols)}
    for i, j in enumerate(result):
        attackers_by_blue[j].append(i)

    destroyed = 0.0
    for j in range(cols):
        probs = [P[i, j] for i in attackers_by_blue[j]]
        if probs:
            survival = 1.0
            for p in probs:
                survival *= (1.0 - p)
            destroyed += v[j] * (1.0 - survival)
    return destroyed


def _hungarian_plus(P, v):
    """1-to-1 Hungarian assignment, greedy fallback for remaining rows."""
    rows, cols = P.shape
    scores = P * v[np.newaxis, :]
    cost = -scores
    row_ind, col_ind = linear_sum_assignment(cost)

    result = [0] * rows
    assigned = set()
    for r, c in zip(row_ind, col_ind):
        result[int(r)] = int(c)
        assigned.add(int(r))

    for i in range(rows):
        if i not in assigned:
            result[i] = int(np.argmax(scores[i]))
    return result


def _swap_improve(result, P, v, max_passes=3):
    """Single-red-unit target swaps until no improvement."""
    rows, cols = P.shape
    cur = result.copy()
    cur_score = _destroyed_value(cur, P, v)

    for _ in range(max_passes):
        improved = False
        for i in range(rows):
            old_j = cur[i]
            for new_j in range(cols):
                if new_j == old_j:
                    continue
                cur[i] = new_j
                ns = _destroyed_value(cur, P, v)
                if ns > cur_score + 1e-10:
                    cur_score = ns
                    improved = True
                    break
                cur[i] = old_j
        if not improved:
            break
    return cur


def process(scene, mode):
    """
    Main processor entry.

    Args:
        scene: scene_io.Scene (name, rows, columns, data={"P", "v"}).
        mode:  "norethink" or "rethink" (from scene_io.RESULT_DIRS).

    Returns:
        list[int] of length scene.rows, each element in [0, scene.columns).
    """
    P = np.array(scene.data["P"], dtype=np.float64)
    v = np.array(scene.data["v"], dtype=np.float64)

    if mode == "norethink":
        return _hungarian_plus(P, v)
    elif mode == "rethink":
        initial = _hungarian_plus(P, v)
        return _swap_improve(initial, P, v)
    else:
        return _hungarian_plus(P, v)
