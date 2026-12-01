"""
B05 processor v4 — GRASP + LNS ruin-&-recreate over tabu search.

Strategy:
  norethink : Hungarian assignment + greedy fill (milliseconds, single-shot)
  rethink   : within a per-scene time budget, iterate:
                1. START either from
                     - GRASP randomized-greedy construction (diversify), or
                     - LNS ruin-&-recreate of the incumbent (intensify):
                       remove the k least-valuable attackers, reinsert them
                       by marginal gain (top-3 randomized choice)
                2. tabu-search improve (1-opt best-admissible moves,
                   tabu list + aspiration; 2-opt pair-swap escape on stall)
                3. keep global best

Objective (maximize expected destroyed blue value):
  blue j survival s[j] = prod(1 - P[i][j]) over attackers i
  destroyed = sum(v[j] * (1 - s[j]))

Move deltas (derived from the objective):
  1-opt (i: j_old -> j_new):
    add   term: +v[j_new] * s[j_new] * P[i][j_new]
    remove term: -v[j_old] * s[j_old] * P[i][j_old] / (1 - P[i][j_old])
  2-opt pair swap (i1: j1 -> j2 while i2: j2 -> j1):
    delta_j2 = v[j2] * s[j2] * (1 - (1-P[i1][j2]) / (1-P[i2][j2]))
    delta_j1 = v[j1] * s[j1] * (1 - (1-P[i2][j1]) / (1-P[i1][j1]))
All vectorized with numpy: scene2 (500x300) 1-opt ~1ms/iter, 2-opt scan ~10ms.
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
    """Caches per-target survival products; supports O(1) move evaluation."""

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
        self.survival[j_old] /= (1.0 - p_old)             # remove attacker i
        self.survival[j_new] *= (1.0 - self.P[i, j_new])  # add attacker i

    def rebuild(self, result):
        """Recompute survival from scratch (kills numerical drift)."""
        self.survival.fill(1.0)
        for i, j in enumerate(result):
            self.survival[j] *= (1.0 - self.P[i, j])


# ──────────────────────────────────────────────────────────────────────
# 2-opt pair-swap escape (vectorized over all (i1, i2) pairs)
# ──────────────────────────────────────────────────────────────────────

def _best_pair_swap(cur, obj, P, v, rows_idx):
    """Best pair swap: i1: cur[i1]->cur[i2] while i2: cur[i2]->cur[i1]."""
    rows = len(cur)
    J = np.asarray(cur)                            # targets per unit
    vs = v[J] * obj.survival[J]                    # per-unit target value*survival

    # A[i1, i2] = delta at target cur[i2] (i2 leaves, i1 joins)
    T1 = P[:, J]                                   # T1[i1, i2] = P[i1, cur[i2]]
    own2 = P[rows_idx, J]                          # P[i2, cur[i2]], broadcast over i1
    A = vs[np.newaxis, :] * (1.0 - (1.0 - T1) / (1.0 - own2)[np.newaxis, :])

    # B[i1, i2] = delta at target cur[i1] (i1 leaves, i2 joins)
    T3 = P[:, J].T                                 # T3[i1, i2] = P[i2, cur[i1]]
    own1 = P[rows_idx, J]                          # P[i1, cur[i1]], broadcast over i2
    B = vs[:, np.newaxis] * (1.0 - (1.0 - T3) / (1.0 - own1)[:, np.newaxis])

    delta = A + B
    delta[rows_idx, rows_idx] = -np.inf            # i1 == i2 forbidden
    delta[J[:, np.newaxis] == J[np.newaxis, :]] = -np.inf  # same-target no-op

    flat = int(np.argmax(delta))
    i1, i2 = divmod(flat, rows)
    return i1, i2, float(delta[i1, i2])


# ──────────────────────────────────────────────────────────────────────
# Tabu search (1-opt moves + 2-opt escape on stall)
# ──────────────────────────────────────────────────────────────────────

def _tabu_search(result, P, v, deadline, tenure=15, stall_limit=400, max_iter=500000):
    """
    Best-admissible-move tabu search. Returns (best_result, best_score).

    A move (i -> j) is tabu if target j was recently left by unit i;
    aspiration overrides tabu when the move would beat best-so-far.
    On stall, tries a 2-opt pair swap before giving up.
    """
    rows, cols = P.shape
    obj = _IncrementalObjective(P, v, result)
    rows_idx = np.arange(rows)

    cur = list(result)
    cur_score = obj.destroyed()
    best = list(cur)
    best_score = cur_score

    tabu_until = np.zeros((rows, cols), dtype=np.int64)
    j_old_arr = np.asarray(cur, dtype=np.int64)

    stall = 0
    it = 0
    while it < max_iter and time.perf_counter() < deadline:
        it += 1

        # 1-opt total delta = add-gain at j + remove-loss at j_old (broadcast).
        add = (obj.v * obj.survival) * P
        p_old = np.minimum(P[rows_idx, j_old_arr], 1.0 - _EPS)
        remove = -obj.v[j_old_arr] * obj.survival[j_old_arr] * p_old / (1.0 - p_old)
        delta = add + remove[:, np.newaxis]
        delta[rows_idx, j_old_arr] = -np.inf       # self-move forbidden

        aspirate = cur_score + delta > best_score
        masked = np.where((tabu_until <= it) | aspirate, delta, -np.inf)

        flat = int(np.argmax(masked))
        i_move, j_new = divmod(flat, cols)
        gain = float(masked[i_move, j_new])
        if gain == -np.inf:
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
                # 2-opt escape before giving up.
                i1, i2, pair_gain = _best_pair_swap(cur, obj, P, obj.v, rows_idx)
                if pair_gain > 1e-9:
                    j1, j2 = cur[i1], cur[i2]
                    obj.apply(i1, j1, j2)
                    obj.apply(i2, j2, j1)
                    cur[i1], cur[i2] = j2, j1
                    j_old_arr[i1], j_old_arr[i2] = j2, j1
                    tabu_until[i1, j1] = it + tenure
                    tabu_until[i2, j2] = it + tenure
                    cur_score += pair_gain
                    stall = 0
                    continue
                break

        if it % 2000 == 0:  # kill floating-point drift
            obj.rebuild(cur)
            cur_score = obj.destroyed()

    return best, best_score


# ──────────────────────────────────────────────────────────────────────
# Construction (GRASP) and perturbation (LNS ruin-&-recreate)
# ──────────────────────────────────────────────────────────────────────

def _grasp_solution(P, v, rng, alpha=0.3):
    """Randomized greedy: units in random order, pick a near-best target by
    marginal gain v_j*s_j*P_ij (restricted candidate list, factor alpha)."""
    rows, cols = P.shape
    survival = np.ones(cols, dtype=np.float64)
    result = [0] * rows
    for i in rng.permutation(rows):
        gains = v * survival * P[i]
        gmax = float(gains.max())
        if gmax <= _EPS:                       # unit hits nothing: random dump
            result[i] = int(rng.integers(cols))
            continue
        cand = np.nonzero((gains >= alpha * gmax) & (gains > _EPS))[0]
        j = int(cand[int(rng.integers(len(cand)))])
        result[i] = j
        survival[j] *= (1.0 - P[i, j])
    return result


def _ruin_recreate(cur, P, v, rng, frac=0.05):
    """Remove the frac*rows least-valuable attackers, reinsert greedily
    (randomized top-3 marginal gain). Smarter than uniform perturbation."""
    rows, cols = P.shape
    obj = _IncrementalObjective(P, v, cur)
    rows_idx = np.arange(rows)

    # per-unit removal cost (destroyed-value lost if i leaves its target)
    p_own = np.minimum(P[rows_idx, np.asarray(cur)], 1.0 - _EPS)
    rem_cost = v[np.asarray(cur)] * obj.survival[np.asarray(cur)] * p_own / (1.0 - p_own)

    k = max(2, int(rows * frac))
    victims = np.argsort(rem_cost)[:k]

    # rebuild survival without the victims
    surv = np.ones(cols, dtype=np.float64)
    victim_set = set(int(i) for i in victims)
    for i in range(rows):
        if i not in victim_set:
            surv[cur[i]] *= (1.0 - P[i, cur[i]])

    # greedy reinsertion, randomized among top-3 marginal targets
    out = list(cur)
    for i in victims[rng.permutation(len(victims))]:
        gains = v * surv * P[i]
        top = np.argsort(gains)[-3:]
        j = int(top[int(rng.integers(len(top)))])
        out[i] = j
        surv[j] *= (1.0 - P[i, j])
    return out


def _ils(P, v, init, time_budget, seed=20261201):
    rng = np.random.default_rng(seed)
    deadline = time.perf_counter() + time_budget

    best, best_score = _tabu_search(init, P, v, deadline)

    while time.perf_counter() < deadline:
        if rng.random() < 0.5:
            start = _grasp_solution(P, v, rng, alpha=float(rng.uniform(0.1, 0.5)))
        else:
            start = _ruin_recreate(best, P, v, rng, frac=float(rng.uniform(0.02, 0.10)))
        loc, loc_score = _tabu_search(start, P, v, deadline)
        if loc_score > best_score + 1e-12:
            best, best_score = loc, loc_score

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

    # best-effort structured logging via processor_runtime (never fatal)
    ctx = None
    if _RUNTIME_AVAILABLE:
        try:
            ctx = RunContext(config={"scene_id": getattr(scene, "name", "?")})
            ctx.sw.start()
            ctx.log.info("process_start", phase="entry",
                         mode=mode, rows=len(P), cols=len(v))
        except Exception:
            ctx = None

    if mode == "norethink":
        result = _hungarian_plus(P, v)
    else:
        # rethink: ILS with a per-scene time budget (seconds).
        budget = float(os.environ.get("PROCESSOR_RETHINK_BUDGET_S", "5"))
        init = _hungarian_plus(P, v)
        result = _ils(P, v, init, time_budget=budget)

    if ctx:
        try:
            ctx.log.info("process_done", phase="exit",
                         elapsed_ms=ctx.sw.elapsed_ms())
            ctx.sw.stop()
            ctx.close()
        except Exception:
            pass

    return result
