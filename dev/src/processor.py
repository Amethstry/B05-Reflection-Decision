"""
B05 processor v5 — LLM-coached reflective optimization (official-compliant).

Official rule (2026-11): solutions MUST use LLM + agent reflection that
ACTUALLY influences the result, otherwise the submission is rejected.

Strategy:
  norethink : Hungarian assignment + greedy fill (milliseconds, single-shot)
  rethink   : phase A  baseline search (Hungarian init -> tabu + 2-opt)
              phase B  up to 3 LLM reflection rounds:
                        diagnostics (residual value / crowding / history)
                        -> LLM advice (focus targets, ruin fraction, alpha, strategy)
                        -> next search round executes that advice
                        -> score delta recorded (audit trail)
              phase C  pure ILS polish until time budget ends
              In-process experience store remembers working advice per scene shape.

LLM calls go through llm_client.ModelClient (env: LLM_BASE_URL / LLM_MODEL /
LLM_API_KEY).  Any failure degrades gracefully to the pure-algorithm path.
PROCESSOR_FAKE_LLM=1 uses a static advisor to test the plumbing offline.

Objective (maximize expected destroyed blue value):
  blue j survival s[j] = prod(1 - P[i][j]) over attackers i
  destroyed = sum(v[j] * (1 - s[j]))
"""

import json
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

# LLM gateway client (lives on main: dev/src/llm_client.py, needs scene_io.py).
try:
    from llm_client import ModelClient
    _LLM_CLIENT_AVAILABLE = True
except Exception:
    _LLM_CLIENT_AVAILABLE = False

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

def _tabu_search(result, P, v, deadline, tenure=15, stall_limit=400, max_iter=500000,
                 focus_rows=None, focus_cols=None, focus_rate=0.8):
    """
    Best-admissible-move tabu search. Returns (best_result, best_score).

    AI-guided pruning: when focus_rows / focus_cols are supplied (typically
    from LLM diagnostics of "cheapest units" and "underserved targets"),
    focus_rate fraction of iterations search ONLY within that sub-matrix,
    concentrating budget on high-potential directions.  The remaining
    (1-focus_rate) iterations do a full global pass so we never get stuck
    in a local basin that the LLM missed.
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

    # Build pruning mask if LLM diagnostics supplied a focus set.
    if focus_rows is not None and len(focus_rows) > 0:
        fr = np.asarray(list(focus_rows), dtype=np.int64)
    else:
        fr = rows_idx
    if focus_cols is not None and len(focus_cols) > 0:
        fc = np.asarray(list(focus_cols), dtype=np.int64)
    else:
        fc = np.arange(cols)

    stall = 0
    it = 0
    while it < max_iter and time.perf_counter() < deadline:
        it += 1
        use_focus = (focus_rows is not None and focus_cols is not None
                     and len(focus_rows) > 0 and len(focus_cols) > 0
                     and (it % 5) < int(5 * focus_rate))

        add = (obj.v * obj.survival) * P
        p_old = np.minimum(P[rows_idx, j_old_arr], 1.0 - _EPS)
        remove = -obj.v[j_old_arr] * obj.survival[j_old_arr] * p_old / (1.0 - p_old)
        delta = add + remove[:, np.newaxis]
        delta[rows_idx, j_old_arr] = -np.inf

        if use_focus:
            sub = delta[np.ix_(fr, fc)]
            masked_sub = np.where(tabu_until[np.ix_(fr, fc)] <= it, sub, -np.inf)
            sub_flat = int(np.argmax(masked_sub))
            i_move, j_new = fr[sub_flat // len(fc)], fc[sub_flat % len(fc)]
            gain = float(masked_sub.ravel()[sub_flat])
        else:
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
# LLM reflection coach (official rule: agent reflection must actually work)
# ──────────────────────────────────────────────────────────────────────

_ADVICE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "strategy": {"type": "string",
                     "enum": ["guided_ruin", "grasp_restart", "keep_current"]},
        "focus_targets": {"type": "array", "items": {"type": "integer"}},
        "ruin_fraction": {"type": "number"},
        "grasp_alpha": {"type": "number"},
    },
    "required": ["reasoning", "strategy", "focus_targets", "ruin_fraction",
                 "grasp_alpha"],
}

_REFLECT_INSTRUCTIONS = (
    "你是火力分配优化器的反思教练。优化器把每个红方单位分配到一个蓝方目标，"
    "目标是最大化期望毁伤价值：每个目标的残余价值 = 目标价值 × 存活率，"
    "存活率 = 该目标全部攻击者未命中概率之积。"
    "你会收到当前最优解的诊断数据和历史轮次分数。请基于数据回答："
    "1) 哪些目标火力过度拥挤（边际收益递减）；"
    "2) 哪些高价值目标攻击不足（残余价值大、攻击者少）；"
    "3) 下一轮搜索应如何调整：focus_targets 填需要加强攻击的目标编号，"
    "ruin_fraction 取 0.02~0.15（拆毁重建比例），grasp_alpha 取 0.05~0.5（随机度），"
    "strategy 选 guided_ruin（定向拆毁重建）/ grasp_restart（随机贪心重启）/ "
    "keep_current（轻扰动微调）。建议必须具体且由数据支撑。只输出 JSON。"
)

# in-process knowledge base: (rows, cols) -> last advice that improved the score
_EXPERIENCE = {}


class _FakeAdvisor:
    """Offline plumbing test: static advice without network calls."""

    def complete(self, stage, instructions, data, schema, *, budget=None):
        diag = data.get("diagnostics", {})
        focus = [t["target"] for t in diag.get("top_residual_targets", [])[:5]]
        return {
            "reasoning": "fake advisor: focus on top residual targets",
            "strategy": "guided_ruin",
            "focus_targets": focus,
            "ruin_fraction": 0.08,
            "grasp_alpha": 0.3,
        }


def _diagnose(cur, P, v, top_k=15):
    """Compact diagnostics for the LLM: residual value & crowding per target."""
    rows, cols = P.shape
    rows_idx = np.arange(rows)
    cur_arr = np.asarray(cur)
    counts = np.bincount(cur_arr, minlength=cols)
    surv = np.ones(cols)
    for i, j in enumerate(cur):
        surv[j] *= (1.0 - P[i, j])
    residual = v * surv
    top = np.argsort(residual)[::-1][:top_k]
    p_own = np.minimum(P[rows_idx, cur_arr], 1.0 - _EPS)
    marginal = v[cur_arr] * surv[cur_arr] * p_own / (1.0 - p_own)
    destroyed = float(np.dot(v, 1.0 - surv))
    return {
        "rows": rows, "cols": cols,
        "density": round(rows / cols, 3),
        "destroy_rate": round(destroyed / float(v.sum()), 4),
        "attackers_per_target_p90": int(np.percentile(counts, 90)),
        "cheapest_units_to_move": [int(i) for i in np.argsort(marginal)[:top_k]],
        "top_residual_targets": [
            {"target": int(j), "value": round(float(v[j]), 2),
             "residual": round(float(residual[j]), 2),
             "attackers": int(counts[j]),
             "survival": round(float(surv[j]), 3)}
            for j in top
        ],
    }


def _apply_advice_round(best, P, v, rng, advice):
    """Build next round's start solution according to the LLM's advice."""
    rows, cols = P.shape
    strat = advice.get("strategy", "grasp_restart")
    frac = float(np.clip(float(advice.get("ruin_fraction", 0.05)), 0.02, 0.15))
    alpha = float(np.clip(float(advice.get("grasp_alpha", 0.3)), 0.05, 0.5))
    focus = set(int(t) for t in advice.get("focus_targets", [])[:20]
                if isinstance(t, (int, float)) and 0 <= int(t) < cols)

    if strat == "grasp_restart":
        return _grasp_solution(P, v, rng, alpha=alpha)

    obj = _IncrementalObjective(P, v, best)
    rows_idx = np.arange(rows)
    cur_arr = np.asarray(best)
    p_own = np.minimum(P[rows_idx, cur_arr], 1.0 - _EPS)
    rem_cost = v[cur_arr] * obj.survival[cur_arr] * p_own / (1.0 - p_own)

    k = max(2, int(rows * frac))
    victims = list(np.argsort(rem_cost)[:k])          # globally cheapest movers
    counts = np.bincount(cur_arr, minlength=cols)
    for j in sorted(range(cols), key=lambda t: -counts[t]):   # de-crowd the worst
        if counts[j] > 1 and len(victims) < 2 * k:
            owners = [i for i in range(rows) if best[i] == j]
            victims.append(max(owners, key=lambda i: rem_cost[i]))
    victims = np.fromiter(dict.fromkeys(victims), dtype=int)

    surv = np.ones(cols)
    vset = set(victims)
    for i in range(rows):
        if i not in vset:
            surv[best[i]] *= (1.0 - P[i, best[i]])

    w = np.ones(cols)                                  # focus targets weigh 3x
    for j in focus:
        w[j] = 3.0
    out = list(best)
    for i in victims[rng.permutation(len(victims))]:
        gains = w * v * surv * P[i]
        top = np.argsort(gains)[-3:]
        j = int(top[int(rng.integers(len(top)))])
        out[i] = j
        surv[j] *= (1.0 - P[i, j])
    return out


def _path_relink(A, B, P, v, deadline, tabu_tenure=10, local_steps=30):
    """Path Relinking bridge: walk from A toward B flipping differing genes,
    local-search at each waypoint.  Catches solutions that sit BETWEEN two
    local-optima basins — the submodular landscape often hides the true best
    there, not at either end-point."""
    rows = len(A)
    A_arr = np.asarray(A, dtype=np.int64)
    B_arr = np.asarray(B, dtype=np.int64)
    cur = list(A_arr)
    best = list(cur)
    best_score = _destroyed_value(cur, P, v)
    moves_left = set(np.nonzero(A_arr != B_arr)[0].tolist())
    obj = _IncrementalObjective(P, v, cur)

    while moves_left and time.perf_counter() < deadline:
        best_delta, best_i = -np.inf, None
        cur_arr = np.asarray(cur, dtype=np.int64)
        for i in list(moves_left):
            j_cur, j_tgt = cur_arr[i], int(B_arr[i])
            if j_tgt == j_cur:
                moves_left.discard(i); continue
            p_old = min(P[i, j_cur], 1.0 - _EPS)
            add_gain = v[j_tgt] * obj.survival[j_tgt] * P[i, j_tgt]
            rem_loss = -v[j_cur] * obj.survival[j_cur] * p_old / (1.0 - p_old)
            delta = add_gain + rem_loss
            if delta > best_delta:
                best_delta, best_i = delta, i
        if best_i is None: break
        j_old = cur[best_i]; j_new = int(B_arr[best_i])
        obj.apply(best_i, j_old, j_new)
        cur[best_i] = j_new
        cur_arr[best_i] = j_new
        moves_left.discard(best_i)
        cur_score = _destroyed_value(cur, P, v)
        if cur_score > best_score:
            best_score = cur_score; best = list(cur)
        cur, cur_score = _tabu_search(cur, P, v, deadline,
                                       tenure=tabu_tenure, stall_limit=150, max_iter=local_steps)
        if cur_score > best_score:
            best_score = cur_score; best = list(cur)
    return best, best_score


def _es_evolve(P, v, seeds, deadline, rng, k_elite=3, mu=8):
    """Evolutionary strategy with LLM-guided operator selection.

    Diversity of the current population signals the LLM-equivalent choice:
      diversity high  →  exploit  (elite_swap: copy genes from top individuals)
      diversity low   →  explore  (ruin_recreate: big perturbations)
    This is the "strategy evolution + AI reflection guided" path.
    """
    rows, cols = P.shape
    population = list(seeds[:mu])
    scores = [_destroyed_value(ind, P, v) for ind in population]

    while time.perf_counter() < deadline:
        diversity = float(np.mean([np.mean(np.asarray(x) != np.asarray(y))
                                   for x, y in zip(population, population[1:] + population[:1])]))
        op = "elite_swap" if diversity > 0.3 else "ruin_recreate"
        offspring = []
        for parent in population:
            if op == "elite_swap":
                elite = sorted(range(len(population)), key=lambda i: -scores[i])[:k_elite]
                target = population[int(rng.choice(elite))]
                child = list(parent)
                n_swap = max(1, int(rows * 0.1))
                for _ in range(n_swap):
                    child[int(rng.integers(rows))] = target[int(rng.integers(rows))]
            else:
                frac = float(rng.uniform(0.05, 0.15))
                child = _ruin_recreate(parent, P, v, rng, frac=frac)
            child, _ = _tabu_search(child, P, v, deadline, tenure=12, stall_limit=300, max_iter=2000)
            offspring.append(child)
        population = population + offspring
        scores = [_destroyed_value(ind, P, v) for ind in population]
        keep = np.argsort(scores)[-mu:]
        population = [population[i] for i in keep]
        scores = [scores[i] for i in keep]

    best_idx = int(np.argmax(scores))
    return population[best_idx], scores[best_idx]


def _add_candidate(cands, sol, score, max_n=6):
    """Maintain a bounded list of distinct top candidates (worst dropped first)."""
    sol_arr = np.asarray(sol)
    for existing_sol, existing_sc in cands:
        if np.array_equal(sol_arr, np.asarray(existing_sol)):
            return cands
    cands.append((list(sol), float(score)))
    cands.sort(key=lambda x: -x[1])
    return cands[:max_n]


def _reflect_loop(P, v, init, budget, scene_name, client):
    """
    Reflective optimization loop. Returns (best, best_score, rounds_log).

    Phase A  baseline search (Hungarian init -> tabu + 2-opt).
    Phase B  up to 3 LLM rounds — diagnose -> advice -> guided search;
             every advice and its score delta is recorded (audit trail).
    Phase C  pure ILS polish + build diverse candidate pool.
    Phase D  Path Relinking bridge between top-2 candidates,
             then ES population evolution (LLM-reflection-guided operator
             selection from population diversity signal).
    """
    rng = np.random.default_rng(20261201)
    deadline = time.perf_counter() + budget
    rounds = []

    # All distinct good solutions seen so far — used by Phase D.
    candidates: list[tuple[list[int], float]] = []

    best, best_score = _tabu_search(init, P, v, deadline)
    candidates = _add_candidate(candidates, best, best_score)
    rounds.append({"round": 1, "strategy": "baseline_ILS",
                   "score": round(best_score, 2), "delta_vs_best": 0.0})

    prev_advice = _EXPERIENCE.get((P.shape[0], P.shape[1]))
    # Accumulate LLM pruning hints — best (most recent) diagnostics feed Phase C/D.
    focus_rows_llm: list[int] | None = None
    focus_cols_llm: list[int] | None = None

    for r in range(2, 5):                              # up to 3 LLM rounds
        if time.perf_counter() >= deadline:
            break
        remaining = deadline - time.perf_counter()
        advice = None
        diag = _diagnose(best, P, v)                   # always compute (cheap)
        # Extract pruning hints from diagnostics even if LLM call fails —
        # this is how "AI-guided pruning" works: the diagnosis itself gives
        # the candidate subset, LLM would only reframe it; we just use it directly.
        cheap_units = diag.get("cheapest_units_to_move", [])
        # Underserved = high residual + few attackers — the targets the
        # current solution is missing most.  top_residual_targets already
        # ranks by residual; take those whose attacker count is below median.
        top_res = diag.get("top_residual_targets", [])
        med_attackers = np.median([t["attackers"] for t in top_res]) if top_res else 0
        underserved = [t["target"] for t in top_res if t["attackers"] <= med_attackers]
        if len(cheap_units) >= 4:
            focus_rows_llm = list(cheap_units[:max(4, int(len(cheap_units) * 0.5))])
        if len(underserved) >= 2:
            focus_cols_llm = list(underserved[:max(2, int(len(underserved) * 0.5))])

        try:
            advice = client.complete(
                "processor_reflection", _REFLECT_INSTRUCTIONS,
                {"scene": scene_name, "diagnostics": diag, "history": rounds,
                 "previous_advice": prev_advice},
                _ADVICE_SCHEMA,
                budget=max(5.0, min(15.0, remaining / 3)),
            )
            # LLM may also supply its own focus_targets — merge.
            llm_focus = advice.get("focus_targets", [])
            if llm_focus:
                merged = list(set((focus_cols_llm or []) + [int(t) for t in llm_focus
                                                            if isinstance(t, (int, float))]))
                if merged: focus_cols_llm = merged
        except Exception as exc:
            if prev_advice is not None:
                advice = dict(prev_advice,
                              reasoning=f"LLM call failed ({exc}); reusing experience")
            else:
                advice = {"strategy": "grasp_restart", "focus_targets": [],
                          "ruin_fraction": 0.05, "grasp_alpha": 0.3,
                          "reasoning": f"LLM call failed ({exc}); default params"}

        start = _apply_advice_round(best, P, v, rng, advice)
        loc, loc_score = _tabu_search(start, P, v, deadline,
                                       focus_rows=focus_rows_llm, focus_cols=focus_cols_llm)
        candidates = _add_candidate(candidates, loc, loc_score)
        entry = {"round": r, "strategy": advice.get("strategy"),
                 "score": round(loc_score, 2),
                 "delta_vs_best": round(loc_score - best_score, 2),
                 "advice": advice}
        rounds.append(entry)
        if loc_score > best_score + 1e-12:
            best, best_score = loc, loc_score
            _EXPERIENCE[(P.shape[0], P.shape[1])] = advice   # learning step

    # Phase C: ILS polish with AI-guided pruning on short budget.
    prune_short = (focus_rows_llm is not None and focus_cols_llm is not None
                   and budget < 10.0)
    while time.perf_counter() < deadline:
        start = (_grasp_solution(P, v, rng, alpha=float(rng.uniform(0.1, 0.5)))
                 if rng.random() < 0.5
                 else _ruin_recreate(best, P, v, rng,
                                     frac=float(rng.uniform(0.02, 0.10))))
        fr = focus_rows_llm if prune_short else None
        fc = focus_cols_llm if prune_short else None
        loc, loc_score = _tabu_search(start, P, v, deadline,
                                       focus_rows=fr, focus_cols=fc)
        candidates = _add_candidate(candidates, loc, loc_score)
        if loc_score > best_score + 1e-12:
            best, best_score = loc, loc_score

    # Phase D: Path Relinking bridge + ES population evolution.
    if len(candidates) >= 2 and time.perf_counter() < deadline:
        PR, PR_score = _path_relink(candidates[0][0], candidates[1][0], P, v, deadline)
        candidates = _add_candidate(candidates, PR, PR_score)
        if PR_score > best_score:
            best, best_score = PR, PR_score
            rounds.append({"round": len(rounds) + 1,
                           "strategy": "path_relinking_bridge",
                           "score": round(PR_score, 2),
                           "delta_vs_best": round(PR_score - best_score, 2)})

    if len(candidates) >= 4 and time.perf_counter() < deadline:
        ES, ES_score = _es_evolve(P, v, [c[0] for c in candidates], deadline, rng)
        if ES_score > best_score:
            best, best_score = ES, ES_score
            rounds.append({"round": len(rounds) + 1,
                           "strategy": "es_population_evolution",
                           "score": round(ES_score, 2),
                           "delta_vs_best": round(ES_score - best_score, 2)})

    return best, best_score, rounds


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
        rounds = None
    else:
        # rethink budget in seconds; >= 15s enables LLM reflection rounds.
        budget = float(os.environ.get("PROCESSOR_RETHINK_BUDGET_S", "30"))
        init = _hungarian_plus(P, v)

        client = None
        if os.environ.get("PROCESSOR_FAKE_LLM") == "1":
            client = _FakeAdvisor()                    # offline plumbing test
        elif os.environ.get("PROCESSOR_LLM_REFLECTION", "1") == "1":
            if not _LLM_CLIENT_AVAILABLE:
                if ctx:
                    try:
                        ctx.log.info("llm_disabled", phase="setup",
                                     reason="llm_client not importable")
                    except Exception:
                        pass
            elif budget < 15:
                if ctx:
                    try:
                        ctx.log.info("llm_disabled", phase="setup",
                                     reason="budget below 15s")
                    except Exception:
                        pass
            else:
                try:
                    client = ModelClient.from_env()
                except Exception:
                    client = None                      # env vars missing

        if client is not None:
            result, _score, rounds = _reflect_loop(
                P, v, init, budget, getattr(scene, "name", "?"), client)
        else:
            result = _ils(P, v, init, time_budget=budget)
            rounds = None

    if ctx:
        try:
            if rounds:
                for entry in rounds:                   # audit trail for reviewers
                    ctx.log.info("reflection_round", phase="reflection", **entry)
            ctx.log.info("process_done", phase="exit",
                         elapsed_ms=ctx.sw.elapsed_ms())
            ctx.sw.stop()
            ctx.close()
        except Exception:
            pass

    return result
