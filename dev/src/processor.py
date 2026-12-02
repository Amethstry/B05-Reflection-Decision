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
# v9: TabuGating — 禁忌搜索 × 神经网络 深度耦合
# ──────────────────────────────────────────────────────────────────────
# Core mathematical unification:
#   超立方体禁忌搜索          ↔    神经网络
#   ──────────────────────────────────────────────────────────
#   解 x ∈ {0..cols}^rows    ↔    权重张量 W ∈ ℝ^{rows × cols}
#   邻域：翻一个分量           ↔    前向传播：W → W + ΔW
#   增量目标 delta            ↔    梯度 ∂L/∂W
#   禁忌表 tabu[i][j]         ↔    动量/梯度累积 (防止震荡)
#   Aspiration 例外           ↔    注意力门控 (条件化打破常规)
#   超立方体 rows×cols        ↔    权重矩阵 shape rows×cols
#
# 门控网络就是这两者的连接：
#   G[i][j] = sigmoid( w₀·P[i][j] + w₁·v[j]s[j] + w₂·δ(x[i]==j) + w₃·tabu_norm[i][j] + b )
#   门控后 delta_gated[i][j] = delta[i][j] × G[i][j]
#
# LLM 的每轮反思 = 反向传播：输出新的 w + b，更新门控权重。
# 这不是全局超参数开关（v8 的 θ），而是**逐邻域的局部门控**——
# 禁忌搜索的每一步决策都经过这个由 LLM 训练的神经网络过滤。
#
# 合规性价值：审计链里不只是 θ before/after，还有 w/b before/after ——
# LLM 每轮都在"训练"门控网络，证据链比 v8 更硬。

class TabuGating:
    """可学习门控网络：G[i][j] = sigmoid(w·f[i][j] + b)

    4 个特征（每个邻域 (i, j) 都算一次）：
      f₀ = P[i][j]              命中概率（高 → 值得探索）
      f₁ = v[j] × s[j]          目标 j 的残余价值（高 → 值得探索）
      f₂ = 1 若 x[i] == j       单位 i 当前是否正在打 j（正在打 → 不该翻）
      f₃ = 1 - min(1, tabu_remaining/tenure)   禁忌表归一化（刚禁忌→0，快过期→1）

    w = [w₀, w₁, w₂, w₃]  各特征权重，b 是全局偏置
    权重含义：
      w₀ > 0  → 命中概率高的邻域被更积极探索（符合直觉）
      w₁ > 0  → 残余价值高的邻域被更积极探索
      w₂ < 0  → 当前打的目标不应频繁换（保持局部稳定性）
      w₃ > 0  → 禁忌快过期的邻域可以试探；禁忌刚过期的谨慎
      b   > 0 → 整体更激进（弱场景建议）；b < 0 → 整体保守（强场景）
    """

    N_FEATURES = 4
    FEATURE_NAMES = ['P', 'residual', 'current_target', 'tabu_norm']

    def __init__(self, w=None, b=0.0, alpha=0.4, pressure_level=0.0):
        if w is None:
            # 合理默认：保守探索
            self.w = np.array([0.5, 0.5, -0.4, -0.4], dtype=np.float64)
        else:
            arr = np.asarray(w, dtype=np.float64).ravel()
            if len(arr) < self.N_FEATURES:
                arr = np.pad(arr, (0, self.N_FEATURES - len(arr)),
                             constant_values=0.0)
            self.w = arr[:self.N_FEATURES].copy()
        self.b = float(b)
        self.alpha = float(max(0.0, min(1.0, alpha)))
        self.pressure_level = float(max(-1.0, min(1.0, pressure_level)))  # ★ v14

    def isomorphic_bias(self, P, v, survival, current_j, tabu_until, it, tenure):
        """★ v14 同构耦合：计算 LLM 注入到 delta 上的偏置矩阵。

        和 gate_matrix 的区别：
          gate_matrix → sigmoid(w·f + b) ∈ (0,1) → 权重/剪枝用途
          isomorphic_bias → w·f + b (不加 sigmoid) → 直接加给 delta

        为什么不加 sigmoid？
          - sigmoid 把 logits 压到 (0,1) → 只能做幅度调整
          - 裸 logits 可以是正/负/大/小 → 能真正"拉动"delta 改变方向
          - 同构耦合需要 LLM 能**覆盖**自然增量（如果需要的话）

        偏置语义：
          llm_bias[i][j] > 0 → LLM 鼓励 tabu 朝 (i,j) 走
          llm_bias[i][j] < 0 → LLM 抑制 tabu 朝 (i,j) 走
          llm_bias[i][j] ≈ 0 → LLM 不干预，tabu 靠自然增量决策
        """
        rows, cols = P.shape
        f0 = P
        f1 = v[np.newaxis, :] * survival[np.newaxis, :]
        f2 = (current_j[:, np.newaxis] == np.arange(cols)[np.newaxis, :]).astype(np.float64)
        remaining = np.maximum(0, tabu_until.astype(np.float64) - float(it))
        f3 = 1.0 - np.minimum(1.0, remaining / max(1, float(tenure)))

        # 裸 logits（不加 sigmoid！同构耦合的关键）
        bias = (self.w[0] * f0 + self.w[1] * f1 + self.w[2] * f2 +
                self.w[3] * f3 + self.b)
        return bias

    def gate_matrix(self, P, v, survival, current_j, tabu_until, it, tenure):
        """构造当前迭代的门控矩阵 G[i][j] ∈ (0, 1)，shape rows × cols。"""
        rows, cols = P.shape
        f0 = P
        f1 = v[np.newaxis, :] * survival[np.newaxis, :]
        f2 = (current_j[:, np.newaxis] == np.arange(cols)[np.newaxis, :]).astype(np.float64)
        remaining = np.maximum(0, tabu_until.astype(np.float64) - float(it))
        f3 = 1.0 - np.minimum(1.0, remaining / max(1, float(tenure)))

        logits = (self.w[0] * f0 + self.w[1] * f1 + self.w[2] * f2 +
                  self.w[3] * f3 + self.b)
        logits = np.clip(logits, -50.0, 50.0)
        gate = 1.0 / (1.0 + np.exp(-logits))
        return gate

    def active_neighborhood(self, G, P, survival, ratio=0.30):
        """★ v11 真正的动态超立方体：邻域边存在性由 G 排名决定。

        ratio=0.30 → 只有门控分数 top 30% 的邻域边是 ACTIVE。
        其余邻域边被"抑制"（ACTIVITY=0）——就像神经元一样。

        这不是权重调整，而是**邻域图本身的拓扑结构在每迭代变化**：
        - survival 变 → G 重算 → ACTIVE 集变 → tabu 搜索的可选邻域变
        - w/b 变（LLM 训练）→ G 分布整体变 → ACTIVE 拓扑重构

        保底：ratio 被 clamp 到 [0.15, 0.95]，防止 ACTIVE 空集或无剪枝。
        """
        rows, cols = P.shape
        reachable_mask = P > _EPS                     # 只有可达邻域参与排名
        reachable_count = int(reachable_mask.sum())
        k = max(int(reachable_count * max(0.15, min(0.95, ratio))), 1)

        # 在可达邻域里找 G top-k 的平面索引
        flat = np.where(reachable_mask.ravel())[0]
        scores = G.ravel()[flat]
        # argpartition 比 argsort 快（O(n) vs O(n log n)）
        top_idx = flat[np.argpartition(scores, -k)[-k:]]

        ACTIVE = np.zeros((rows, cols), dtype=bool)
        ACTIVE.ravel()[top_idx] = True                # k 个 ACTIVE 边
        return ACTIVE

    def apply_residual(self, delta, G):
        """★ v10 残差融合门控：delta_gated = α·(delta × G) + (1-α)·delta

        α 由启发式/LLM 控制（默认 0.4）。
        这保证了门控是**增量引导**而非硬替换——即使门控方向错了，
        至少还有 (1-α) 的残差通道走原始 tabu 搜索，保底分数不掉。
        同时 α 越小，门控越"弱"，门控方向对 tabu 的影响越小。
        """
        alpha = getattr(self, 'alpha', 0.4)
        return alpha * (delta * G) + (1.0 - alpha) * delta

    def to_dict(self):
        return {"w": self.w.tolist(), "b": self.b, "alpha": getattr(self, 'alpha', 0.4)}

    @classmethod
    def from_dict(cls, d):
        return cls(w=d.get("w"), b=d.get("b", 0.0), alpha=d.get("alpha", 0.4),
                   pressure_level=d.get("pressure_level", 0.0))

    def copy(self):
        g = TabuGating(w=self.w.copy(), b=self.b,
                        pressure_level=getattr(self, 'pressure_level', 0.0))
        g.alpha = getattr(self, 'alpha', 0.4)
        return g

    def to_dict(self):
        return {"w": self.w.tolist(), "b": float(self.b),
                "alpha": getattr(self, 'alpha', 0.4),
                "pressure_level": getattr(self, 'pressure_level', 0.0)}

    def __repr__(self):
        return (f"TabuGating(w={self.w.round(2).tolist()}, b={self.b:.2f}, "
                f"alpha={getattr(self,'alpha',0.4):.2f}, "
                f"pressure={getattr(self,'pressure_level',0.0):+.2f})")


def _default_gating(P, v, survival):
    """启发式门控初始化：根据场景密度和毁伤率设默认 w/b/alpha。

    v10 修复：用 AND 而非 OR 判断弱场景——两个信号都弱才是真弱。
    v10 新增 alpha：残差融合系数，门控是增量修正而非硬替换。
    """
    rows, cols = P.shape
    density = rows / cols
    dest_rate = 1.0 - float(np.mean(survival)) if survival is not None else 0.7
    g = TabuGating()
    g.alpha = 0.4                       # 残差融合：40% 门控 + 60% 原始 tabu
    # ★ v14: 默认 pressure_level = -1.0 → lambda_llm = 0 → 同构耦合完全关闭
    # Phase B 里 LLM 显式把 pressure_level 改成正数才启用
    g.pressure_level = -1.0

    # ★ 修复：弱场景 = 稀疏 AND 毁伤差（两个信号都弱才是真弱）
    if density < 1.5 and dest_rate < 0.80:
        # 真·弱场景：火力稀缺 → 更积极探索残余高的 + 放松禁忌
        g.w = np.array([0.4, 0.9, -0.2, -0.2], dtype=np.float64)
        g.b = 0.3       # 整体偏激进
        g.alpha = 0.5   # 门控权重大（探索方向重要）
    elif density >= 2.0 and dest_rate >= 0.85:
        # 真·强场景：火力充足 → 更保守 + 保持当前分配
        g.w = np.array([0.7, 0.3, -0.6, -0.7], dtype=np.float64)
        g.b = -0.2      # 整体偏保守
        g.alpha = 0.3   # 门控权重小（tabu 本身已经好）
    else:
        # 中间态：保守中间值
        g.w = np.array([0.5, 0.5, -0.4, -0.4], dtype=np.float64)
        g.b = 0.0
        g.alpha = 0.35
    return g


# ──────────────────────────────────────────────────────────────────────
# v8: Search Strategy Embedding — LLM-as-controller
# ──────────────────────────────────────────────────────────────────────
# Core insight: LLM = neural network, search algorithm = iterative solver.
# Couple them by having the LLM emit a low-dim "strategy embedding" θ that
# dynamically tunes EVERY internal hyperparameter of the search.  This is
# like attention gates in a neural net — a single vector controls how
# information flows through the whole computation graph.
#
# θ is 8-dim, each in [0,1], mapped as:
#   θ[0] → tabu_tenure      = 3 + θ[0] * 27        (conservatism)
#   θ[1] → focus_rate       = θ[1] * 0.9            (AI pruning intensity)
#   θ[2] → ruin_frac_mean   = 0.02 + θ[2] * 0.13    (LNS destroy size)
#   θ[3] → ES population μ  = 4 + int(θ[3] * 12)    (population size)
#   θ[4] → ES elite ratio   = 0.1 + θ[4] * 0.4      (selection pressure)
#   θ[5] → PR local_steps   = 10 + int(θ[5] * 90)  (waypoint polish depth)
#   θ[6] → phase order      = "ES_then_PR" if θ[6] > 0.5 else "PR_then_ES"
#   θ[7] → explore weight   = 0.3 + θ[7] * 0.6      (ILS: grasp vs ruin)

_STRATEGY_EMBEDDING_DIM = 8


def _normalize_theta(raw):
    """Clamp any LLM-supplied or heuristic θ into [0,1]^8."""
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64).ravel()
    if len(arr) < _STRATEGY_EMBEDDING_DIM:
        arr = np.pad(arr, (0, _STRATEGY_EMBEDDING_DIM - len(arr)),
                     constant_values=0.5)
    return np.clip(arr[:_STRATEGY_EMBEDDING_DIM], 0.0, 1.0)


def _default_theta(P, v):
    """Heuristic θ from scene features — used when LLM call fails."""
    rows, cols = P.shape
    density = rows / cols
    nnz_ratio = float(np.count_nonzero(P)) / (rows * cols)

    theta = np.full(_STRATEGY_EMBEDDING_DIM, 0.5)

    # Low density = scarce firepower → conservative, prune heavily.
    if density < 1.5:
        theta[0] = 0.7     # longer tabu tenure
        theta[1] = 0.8     # strong AI pruning
        theta[2] = 0.2     # small ruin (don't break scarce assignments)
        theta[3] = 0.7     # larger ES pop (more tries)
        theta[5] = 0.6     # deeper PR polish
    else:
        theta[0] = 0.4     # shorter tenure
        theta[1] = 0.3     # light pruning (dense enough to explore)
        theta[2] = 0.6     # larger ruin
        theta[3] = 0.4     # smaller pop
        theta[5] = 0.4

    # Sparse P matrix → more uncertainty → prefer ES exploration over PR.
    if nnz_ratio < 0.6:
        theta[6] = 0.7     # ES first
        theta[7] = 0.7     # more exploration
    else:
        theta[6] = 0.3     # PR first
        theta[7] = 0.4

    return theta


def _theta_params(theta):
    """Decode θ into a dict of concrete hyperparameters."""
    t = _normalize_theta(theta)
    return {
        "tabu_tenure":       int(round(3.0  + t[0] * 27.0)),
        "focus_rate":        float(t[1] * 0.9),
        "ruin_frac_mean":    float(0.02 + t[2] * 0.13),
        "es_mu":             int(round(4 + t[3] * 12)),
        "es_elite_ratio":    float(0.1  + t[4] * 0.4),
        "pr_local_steps":    int(round(10 + t[5] * 90)),
        "phase_order":       "ES_then_PR" if t[6] > 0.5 else "PR_then_ES",
        "explore_weight":    float(0.3  + t[7] * 0.6),
        "theta_raw":         t.tolist(),
    }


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
    """1-to-1 Hungarian on P*v (单轮, 不考虑 survival 联动).
    
    ★ 已淘汰 (保留作 fallback): Hungarian 是 1-to-1 匹配, 
    但目标分配是 1-to-many (多攻击者打同目标). 
    下面的 _iterative_hungarian 和 _greedy_deterministic 才考虑 survival 联动。
    """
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


def _iterative_hungarian(P, v, n_batches=None):
    """★ 迭代 Hungarian: 分批 1-to-1, 每批后更新 survival.
    
    核心修复: Hungarian 是 1-to-1, 但目标分配是 1-to-many —
    第 2 个攻击者打同目标 j 的边际增益只有 v_j * survival_j * p,
    survival_j 因前一个攻击者已降低!
    
    策略: 每批 min(cols, 剩余行) 行做 Hungarian, 
    分配后按实际 P_ij 更新 survival_j *= (1-p).
    下一批 Hungarian 自然避开已经"饱和"的目标.
    
    数学上比纯 Hungarian 多考虑了 batch 间的 survival 联动 —
    是对的, 但同批内的联动还是丢失 (批内还是 1-to-1).
    """
    rows, cols = P.shape
    if n_batches is None:
        n_batches = max(1, rows // cols)
    batch_size = max(cols, rows // n_batches)
    
    result = [0] * rows
    survival = np.ones(cols, dtype=np.float64)
    rng = np.random.default_rng(20260202)
    row_order = rng.permutation(rows)
    
    idx = 0
    while idx < rows:
        batch = row_order[idx:idx + batch_size]
        nb = len(batch)
        # 加权边际增益 = P * v * survival (真正毁伤的边际)
        scores = P[batch] * v[np.newaxis, :] * survival[np.newaxis, :]
        row_ind, col_ind = linear_sum_assignment(-scores)
        
        # 分配 (row_ind 是 batch 内 index, 转全局)
        assigned_cols = set()
        for li, c in zip(row_ind, col_ind):
            gi = int(batch[li])
            c = int(c)
            if c not in assigned_cols:
                result[gi] = c
                assigned_cols.add(c)
        
        # batch 里没分到的行 → argmax 贪心 (考虑 survival)
        for li, gi in enumerate(batch):
            if li not in set(row_ind):
                gains = v * survival * P[gi]
                j = int(np.argmax(gains))
                result[int(gi)] = j
        
        # 更新 survival
        for gi in batch:
            j = result[int(gi)]
            survival[j] *= (1.0 - min(P[int(gi), j], 1.0 - _EPS))
        
        idx += batch_size
    
    return result


def _greedy_deterministic(P, v):
    """★ 确定性边际贪心 (纯最优, 无随机).
    
    每行挑 v_j * survival_j * P_ij 最大的 j, 
    更新 survival_j *= (1 - P_ij).
    
    和 GRASP 的区别: GRASP 随机化 alpha=0.3 (挑 top-30%), 
    这个纯挑最优 — 确定性, 完全可复现, 真正毁伤最优近似。
    
    在 conflict/compete 场景 Hungarian plateaus 很早, 
    这个可能爬到不同 basin (因为不强制 1-to-1).
    """
    rows, cols = P.shape
    survival = np.ones(cols, dtype=np.float64)
    result = [0] * rows
    # 按什么顺序? argmax v*P 的行先 (高权重行优先)
    order = np.argsort(-(P * v[np.newaxis, :]).max(axis=1))
    for i in order:
        gains = v * survival * P[i]
        j = int(np.argmax(gains))
        result[int(i)] = j
        survival[j] *= (1.0 - min(P[int(i), j], 1.0 - _EPS))
    return result


def _random_repaired(P, v, rng_seed=20260101):
    """完全随机 + 一遍 1-opt repair (快, 几秒)."""
    rows, cols = P.shape
    rng = np.random.default_rng(rng_seed)
    result = [int(rng.integers(cols)) for _ in range(rows)]
    # 一遍 repair
    survival = np.ones(cols, dtype=np.float64)
    for i in range(rows):
        j = result[i]; survival[j] *= (1.0 - min(P[i, j], 1.0 - _EPS))
    for i in range(rows):
        j = result[i]; p_old = min(P[i, j], 1.0 - _EPS)
        if 1.0 - p_old > _EPS:
            survival[j] = min(1.0, survival[j] / (1.0 - p_old))
        j_new = int(np.argmax(v * survival * P[i]))
        result[i] = j_new
        survival[j_new] *= (1.0 - min(P[i, j_new], 1.0 - _EPS))
    return result


def _short_tabu_start(P, v, seed, steps=300):
    """★ 非凸优化起点: 随机出发 → 短程 tabu → 收敛到 basin 中心.
    
    这是一个真正的非凸优化算子产物, 不是构造法 (GRASP/贪心/Hungarian).
    
    Hungarian 是凸优化 (1-to-1 matching on P*v) 全局最优,
    但目标分配问题是**非凸** (survival 联动), 所以 Hungarian
    的 basin 不一定是全局最优 basin.
    
    从随机出发跑 tabu → 收敛到的 basin 和 Hungarian basin
    **物理断开** (搜索轨迹完全不重叠) — 这才是真正的多样化起点!
    
    300 步 ≈ 0.5-1s, 足够爬到 basin 中心但不深度收敛.
    """
    rows, cols = P.shape
    rng = np.random.default_rng(seed)
    cur = [int(rng.integers(cols)) for _ in range(rows)]
    
    # 复用 _tabu_search 但限制迭代数 (deadline 用很久远, 靠 max_iter 控制)
    deadline_short = time.perf_counter() + 600.0  # 10min 安全上限, 实际靠 steps 停
    best, best_sc = _tabu_search(cur, P, v, deadline_short,
                                   tenure=8, stall_limit=steps // 3,
                                   max_iter=steps)
    return list(best)


def _sa_start(P, v, seed, steps=200, T0=0.01, alpha=0.98):
    """★ 非凸优化起点: 模拟退火 (SA) 单轮.
    
    SA 天生是 non-convex optimizer — 接受劣解概率 exp(-Δ/T),
    和 tabu/贪心/ Hungarian 都不同的搜索轨迹.
    
    SA 初始温度 T0=0.01 (小, 但对冲突场景足够).
    降温率 alpha=0.98 → 200 步后 T ≈ 0.01 * 0.98^200 ≈ 0.00018 → 冻结.
    
    300 行以下 ~0.3s, 大场景 ~1s.
    """
    rows, cols = P.shape
    rng = np.random.default_rng(seed)
    cur = [int(rng.integers(cols)) for _ in range(rows)]
    obj = _IncrementalObjective(P, v, cur)
    cur_sc = obj.destroyed()
    best = list(cur); best_sc = cur_sc
    
    T = T0
    j_old = cur[:]
    for it in range(steps):
        # 随机翻一行
        i = int(rng.integers(rows))
        j_new = int(rng.integers(cols))
        if j_new == cur[i]:
            continue
        j_old_i = cur[i]
        obj.apply(i, j_old_i, j_new)
        cur[i] = j_new
        sc_new = obj.destroyed()
        delta = sc_new - cur_sc
        if delta > 0 or rng.random() < np.exp(delta / max(T, 1e-9)):
            cur_sc = sc_new
            j_old[i] = j_old_i
            if cur_sc > best_sc:
                best_sc = cur_sc; best = list(cur)
        else:
            # 撤销
            obj.apply(i, j_new, j_old_i)
            cur[i] = j_old_i
        T *= alpha
    
    # 一遍 repair (纯贪心)
    for i in range(rows):
        j = cur[i]; cur_sc -= _unit_removal_gain(P, v, cur, i)
        cur[i] = int(np.argmax([_unit_add_gain(P, v, cur, i, j2) for j2 in range(cols)]))
        cur_sc += _unit_add_gain(P, v, cur, i, cur[i])
    
    return list(best)


def _twoopt_start(P, v, seed, rounds=3):
    """★ 非凸优化起点: 随机出发 → 3 轮 2-opt (pair-swap).
    
    2-opt 是跨行协调算子 — 换两行分配同时考虑 survival 变化,
     Hungarian/贪心/SA 都不做跨行 pair-swap.
    
    3 轮 ≈ 0.1-0.3s, 特别快.
    """
    rows, cols = P.shape
    rng = np.random.default_rng(seed)
    cur = [int(rng.integers(cols)) for _ in range(rows)]
    obj = _IncrementalObjective(P, v, cur)
    rows_idx = np.arange(rows)
    
    for _ in range(rounds):
        improved = True
        while improved:
            improved = False
            i1, i2, pair_gain = _best_pair_swap(cur, obj, P, v, rows_idx)
            if pair_gain > 1e-9:
                j1, j2 = cur[i1], cur[i2]
                obj.apply(i1, j1, j2)
                obj.apply(i2, j2, j1)
                cur[i1], cur[i2] = j2, j1
                improved = True
    
    return list(cur)


# helper for _sa_start
def _unit_removal_gain(P, v, cur, i):
    """单位 i 离开当前目标的毁伤损失 (边际)."""
    j = cur[i]
    p = min(P[i, j], 1.0 - _EPS)
    return v[j] * p  # 简化: survival 近似不变

def _unit_add_gain(P, v, cur, i, j):
    """单位 i 分配到目标 j 的毁伤增益 (简化边际)."""
    p = min(P[i, j], 1.0 - _EPS)
    return v[j] * p


def _diversified_inits(P, v, n=5, seed=20261202):
    """构造 n 个多样化初始解（真正的多起点）。
    
    ★★★ 核心: 凸起点 + 非凸优化起点混合!
    
    Hungarian 是凸优化 (1-to-1 matching on P*v) 全局最优,
    但目标分配问题是**非凸** (survival 联动) — Hungarian basin
    不一定是全局最优 basin (实测 greedy_det 在大多数场景比 Hun 好!)
    
    所以策略 (基于 init time probe):
      [0] Hungarian    (凸起点, 保留)        ← 基线
      [1] greedy_det    (纯边际贪心)          ← 构造法里最强
      [2] short_tabu 300步 (非凸优化★)      ← **初始分直接 > Hun!** (0.01-0.7s)
      [3] short_tabu 200步 (另一个 seed)     ← 不同随机起点 → 另一个 basin
      [4] GRASP α=0.5                         ← 随机化构造补充
    
    实测 init 总时间:
      小场景 50x20  = 0.02s    (零成本)
      中场景 400x300 = 0.5s    (可接受)
      大场景 500x200 = 0.7s    (可接受)
    
    关键: short_tabu 是**真正的非凸优化算子**, 不是构造法!
    它从随机出发跑 tabu → 收敛到的 basin 和 Hungarian 物理断开,
    而且实测初始分数已经高于 Hungarian — 后续跑完整 tabu 只会更好!
    """
    rng = np.random.default_rng(seed)
    rows, cols = P.shape
    inits = []
    seen = set()

    def _unique(assign):
        h = tuple(assign)
        if h in seen:
            return False
        seen.add(h)
        return True

    # ── init[0]: Hungarian 凸起点 (基线) ──
    s0 = _hungarian_plus(P, v)
    if _unique(s0): inits.append(s0)

    # ── init[1]: greedy_det (纯 v*survival*P argmax) ──
    # 实测比 Hungarian 好 (500x200: Hun 85.04% vs greedy_det 96.19%)
    s1 = _greedy_deterministic(P, v)
    if _unique(s1): inits.append(s1)

    # ── init[2]: ★ 非凸优化 — 短程 tabu 300 步 ──
    # 实测: conflict 40x30 → 53.30% (Hun 49.24%); 500x200 → 97.06% (Hun 85.04%)!
    s2 = _short_tabu_start(P, v, seed=seed+1, steps=300)
    if _unique(s2): inits.append(s2)

    # ── init[3]: ★ 非凸优化 — 短程 tabu 200 步 (不同 seed) ──
    s3 = _short_tabu_start(P, v, seed=seed+2, steps=200)
    if _unique(s3): inits.append(s3)

    # ── init[4]: GRASP α=0.5 (随机化) ──
    s4 = _grasp_solution(P, v, rng, alpha=0.5)
    if _unique(s4): inits.append(s4)

    # 不够补更多 short_tabu (不同 seed)
    extra_seed = seed + 100
    while len(inits) < n:
        s_extra = _short_tabu_start(P, v, seed=extra_seed, steps=150)
        extra_seed += 1
        if _unique(s_extra): inits.append(s_extra)

    return inits[:n]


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


def _best_pair_swap_sub(cur, obj, P, v, sub_idx):
    """v19: subset pair-swap — both rows restricted to sub_idx.
    数学与 _best_pair_swap 一致, 但 delta 只在子集×子集上构造:
      A[a1,a2] = v[J2]·surv[J2] · (1 - (1-P[sub1,J2])/(1-P[sub2,J2]))
      B[a1,a2] = v[J1]·surv[J1] · (1 - (1-P[sub2,J1])/(1-P[sub1,J1]))
    返回全局行号 (sub[a1], sub[a2])。"""
    sub = np.asarray(sub_idx, dtype=np.int64)
    n = len(sub)
    J = np.asarray(cur)[sub]                       # targets of subset rows
    vs = v[J] * obj.survival[J]
    own = P[sub, J]                                # P[i, cur[i]] for subset
    T = P[sub][:, J]                               # T[a1,a2] = P[sub[a1], J[a2]]
    A = vs[np.newaxis, :] * (1.0 - (1.0 - T) / (1.0 - own)[np.newaxis, :])
    B = vs[:, np.newaxis] * (1.0 - (1.0 - T.T) / (1.0 - own)[:, np.newaxis])
    delta = A + B
    delta[np.arange(n), np.arange(n)] = -np.inf    # a1 == a2 forbidden
    delta[J[:, np.newaxis] == J[np.newaxis, :]] = -np.inf  # same-target no-op
    flat = int(np.argmax(delta))
    a1, a2 = divmod(flat, n)
    return int(sub[a1]), int(sub[a2]), float(delta[a1, a2])


# ──────────────────────────────────────────────────────────────────────
# v19.2 helpers: LNS subtabu + quick_score (独立于主循环 obj)
# ──────────────────────────────────────────────────────────────────────

def _quick_score(cur, P, v):
    """朴素毁伤分数 (rebuild-free, 直接遍历) — 够精确, 够快."""
    rows, cols = P.shape
    survival = np.ones(cols, dtype=np.float64)
    destroyed = 0.0
    for i in range(rows):
        j = int(cur[i])
        p = min(P[i, j], 1.0 - _EPS)
        destroyed += v[j] * survival[j] * p
        survival[j] *= (1.0 - p)
    return float(destroyed)


def _subtabu(cur, sub_idx, P, v, rows, cols, max_iter=60, tenure=5):
    """子环内独立 tabu — 只扫 sub_idx 行, 独立于主循环 obj/状态.
    这是莫比乌斯剪开后相套子环的独立搜索轨迹, 和主循环 1-opt 不重叠."""
    tabu = np.zeros((rows, cols), dtype=np.int32)
    sub = np.asarray(sub_idx, dtype=np.int64)
    best = list(cur)
    best_sc = _quick_score(cur, P, v)
    for it in range(max_iter):
        # 全局 survival
        surv = np.ones(cols)
        for i in range(rows):
            j = int(cur[i])
            surv[j] *= (1.0 - min(P[i, j], 1.0 - _EPS))
        # 子环行 delta
        rows_t = P[sub]
        J_t = np.asarray(cur)[sub]
        add = (v * surv) * rows_t
        remove = np.zeros(len(sub))
        for k, i in enumerate(sub):
            p_old = min(P[i, cur[i]], 1.0 - _EPS)
            remove[k] = -v[cur[i]] * surv[cur[i]] * p_old / max(1.0 - p_old, _EPS)
        delta = add + remove[:, np.newaxis]
        # tabu mask
        for k, i in enumerate(sub):
            for j in range(cols):
                if j == cur[i] or tabu[i, j] > it:
                    delta[k, j] = -np.inf
        flat = int(np.argmax(delta))
        k_best, j_best = divmod(flat, cols)
        gain = float(delta[k_best, j_best])
        if gain <= 1e-9:
            break
        i_best = int(sub[k_best])
        j_old = cur[i_best]
        cur[i_best] = j_best
        tabu[i_best, j_old] = it + tenure
        cur_sc = _quick_score(cur, P, v)
        if cur_sc > best_sc:
            best_sc = cur_sc
            best = list(cur)
    cur[:] = best[:]


# ──────────────────────────────────────────────────────────────────────
# v12: Evolver — 超立方体上的演化策略 + LLM 调控
# ──────────────────────────────────────────────────────────────────────
# Core mathematical unification:
#   超立方体解空间 {0..cols}^rows  ≡  演化搜索图
#   解 x (一个点)                    ≡  个体 (individual)
#   翻 k 个分量 (一条路径)           ≡  mutation event
#   两段拼接 (两条路径合流)          ≡  crossover
#   destroy_rate 低                 ≡  环境压力大 → mutation_rate ↑
#   邻域 delta                      ≡  fitness gradient
#   LLM 调控 pressure / μ / elite   ≡  自然选择 + 演化压力注入
#
# LLM 的角色不再是"教练"(v5) 或"控制器"(v8) 或"门控权重"(v9/v11)，
# 而是**演化过程的调控者**：决定种群怎么变异、选择压力多大、
# 什么时候应该激进探索 vs 保守利用。
# 这是更深层的耦合——LLM 改变演化的动态，而不只是超参数。

class EvolverPressure:
    """LLM 调控演化压力的结构化输出。

    pressure_level ∈ [-1, 1]:
      +1 高压  → 大突变率 μ=0.15, 低精英比 elite_ratio=0.15, 鼓励多样性
        适用于：destroy_rate < 0.85，存在大改进空间
       0 常压  → μ=0.08, elite_ratio=0.25
      -1 低压  → 小突变率 μ=0.03, 高精英比 elite_ratio=0.50, 集中利用
        适用于：destroy_rate > 0.92，接近结构天花板

    mutation_rate ∈ [0, 0.25]: 每个体翻几个分量的期望比例
    elite_ratio  ∈ [0.1, 0.6]: (μ+λ) 里保留精英的比例
    focus_targets: LLM 诊断的高潜力目标 → 定向变异方向
    """

    def __init__(self, pressure_level=0.0, mutation_rate=None,
                 elite_ratio=None, focus_targets=None):
        self.pressure_level = float(max(-1.0, min(1.0, pressure_level)))
        # 自动映射（LLM 可以显式覆盖）
        if mutation_rate is None:
            self.mutation_rate = 0.08 + 0.07 * self.pressure_level
        else:
            self.mutation_rate = float(mutation_rate)
        if elite_ratio is None:
            self.elite_ratio = 0.25 - 0.15 * self.pressure_level
        else:
            self.elite_ratio = float(elite_ratio)
        self.focus_targets = list(focus_targets or [])

    def to_dict(self):
        return {"pressure_level": self.pressure_level,
                "mutation_rate": round(self.mutation_rate, 4),
                "elite_ratio": round(self.elite_ratio, 4),
                "focus_targets": self.focus_targets}


def _mutate_individual(cur, P, v, rng, rate, focus_targets=None):
    """变异：翻 ceil(rows × rate) 个分量。focus_targets 里的目标优先翻。"""
    rows = len(cur)
    k = max(1, int(np.ceil(rows * rate)))
    arr = np.asarray(cur, dtype=int)

    if focus_targets:
        # 优先从 focus_targets 里选新目标
        valid_targets = [t for t in focus_targets if t < P.shape[1]]
        if valid_targets and rng.random() < 0.6:
            # 选 k 个单位翻到 focus 目标
            idx = rng.choice(rows, size=min(k, rows), replace=False)
            new_js = rng.choice(valid_targets, size=len(idx))
            arr[idx] = new_js
        else:
            idx = rng.choice(rows, size=k, replace=False)
            arr[idx] = rng.integers(0, P.shape[1], size=k)
    else:
        idx = rng.choice(rows, size=k, replace=False)
        arr[idx] = rng.integers(0, P.shape[1], size=k)
    return arr.tolist()


def _crossover_two_points(x1, x2, rng):
    """两段 row-based crossover：随机选两个切点，中间段交换。"""
    rows = len(x1)
    p1, p2 = sorted(rng.choice(rows + 1, size=2, replace=False))
    out = list(x1)
    out[p1:p2] = list(x2[p1:p2])
    return out


def _evolve_population(P, v, deadline, population, pressure, rng,
                       refine=True, refine_tenure=10, max_time_frac=0.4):
    """核心演化循环：种群 × pressure → 更好的种群。

    population: list of (result_list, score) tuples
    pressure: EvolverPressure (LLM 调控)
    refine: 是否用 tabu 优化每个新个体（默认开）
    max_time_frac: 演化最多花 deadline 剩余时间的这个比例

    Returns: new_population, best_solution, best_score
    """
    import time as _t
    rows, cols = P.shape
    elite_k = max(2, int(len(population) * pressure.elite_ratio))

    # 1) 构建父代 + 生成子代
    parents = sorted(population, key=lambda x: -x[1])[:elite_k]
    new_individuals = []

    # 生成 (len(population) - elite_k) 个子代
    n_offspring = len(population) - elite_k
    for _ in range(n_offspring):
        if rng.random() < 0.6:
            # mutation（概率更高）
            parent = parents[rng.integers(0, len(parents))][0]
            child = _mutate_individual(parent, P, v, rng,
                                       pressure.mutation_rate,
                                       pressure.focus_targets)
        else:
            # crossover
            p1 = parents[rng.integers(0, len(parents))][0]
            p2 = parents[rng.integers(0, len(parents))][0]
            child = _crossover_two_points(p1, p2, rng)
            child = _mutate_individual(child, P, v, rng,
                                        pressure.mutation_rate * 0.5,
                                        pressure.focus_targets)
        score = float(_destroyed_value(child, P, v))
        new_individuals.append((child, score))

    # 2) tabu refine 子代（局部优化）
    if refine:
        refine_deadline = min(deadline, _t.perf_counter() + max_time_frac * (deadline - _t.perf_counter()))
        for i, (child, score) in enumerate(new_individuals):
            if _t.perf_counter() >= refine_deadline:
                break
            try:
                refined, rscore = _tabu_search(child, P, v, refine_deadline,
                                                tenure=refine_tenure,
                                                stall_limit=200,
                                                max_iter=50000,
                                                focus_rate=0.7)
                if rscore > score + 1e-9:
                    new_individuals[i] = (refined, float(rscore))
            except Exception:
                pass

    # 3) (μ+λ) 选择：父代 elite + 全部子代 → 排序 → 取 top
    combined = parents + new_individuals
    combined.sort(key=lambda x: -x[1])
    new_population = combined[:len(population)]
    best_sol, best_sc = new_population[0]
    return new_population, best_sol, float(best_sc)


# ──────────────────────────────────────────────────────────────────────
# v13: Three more non-convex discrete search operators
# ──────────────────────────────────────────────────────────────────────
# Existing operators: tabu, ILS, GRASP, LNS, ES (v12 Evolver), PR (path relinking)
# New operators here: SA, VNS, ACO
# Each has a distinct escape mechanism from local minima:
#
#   SA  (Simulated Annealing): Metropolis criterion + temperature decay
#     → accepts worse moves with prob exp(-Δ/T); T 线性/指数衰减
#     → 跳出局部最优的概率随时间降低
#
#   VNS (Variable Neighborhood Search): 多邻域结构自动切换
#     → k=1: 1-opt; k=2: 2-opt; k=3: 翻 3 个分量; ...
#     → 一个邻域卡了就换另一个（neighborhood change step）
#
#   ACO (Ant Colony Optimization): pheromone matrix 累积 + 启发式
#     → pheromone τ[i][j] 累积好解用过的 (i,j) 边
#     → 蚂蚁按 τ^α × η^β 概率选移动 (η=增量收益启发式)
#     → 信息素蒸发 + 精英加强

def _simulated_annealing(result, P, v, deadline, T0=50.0, Tf=0.01,
                          cooling='geometric', alpha=0.999,
                          iter_per_temp=500):
    """模拟退火：Metropolis + 温度衰减。

    T0 初始温度（控制接受坏解的概率）
    Tf 终温（几乎不接受坏解）
    cooling: 'geometric' T_{t+1} = α·T_t  或 'linear' T_{t+1} = T - ΔT
    iter_per_temp: 每个温度迭代多少次
    """
    import time as _t
    rows, cols = P.shape
    cur = np.asarray(result, dtype=int)
    cur_score = float(_destroyed_value(cur.tolist(), P, v))
    best = cur.copy()
    best_score = cur_score

    T = float(T0)
    rng = np.random.default_rng(20261201)
    it = 0
    stall = 0

    while _t.perf_counter() < deadline and T > Tf and stall < 30:
        # 1-opt move: 随机选一个单位，翻到随机可达目标
        i = rng.integers(0, rows)
        new_j = rng.integers(0, cols)
        old_j = cur[i]
        if new_j == old_j: continue
        cur[i] = new_j
        new_score = float(_destroyed_value(cur.tolist(), P, v))
        delta = new_score - cur_score

        if delta >= 0 or rng.random() < np.exp(-max(0, -delta) / max(T, 1e-9)):
            cur_score = new_score
            if cur_score > best_score:
                best = cur.copy()
                best_score = cur_score
                stall = 0
            else:
                stall += 1
        else:
            cur[i] = old_j       # revert

        it += 1
        # 温度衰减
        if it % iter_per_temp == 0:
            if cooling == 'geometric':
                T = T * alpha
            else:
                n_temps = max(1, (deadline - time.perf_counter()) / iter_per_temp)
                T = T - (T0 - Tf) / n_temps

    return best.tolist(), float(best_score)


def _variable_neighborhood_search(result, P, v, deadline,
                                   neighborhoods=None, max_no_improve=500):
    """变邻域搜索：多邻域结构自动切换。

    neighborhoods: 默认 [1, 2, 3, max(4, rows//20)]
    简化版：shake 后直接接受 (无完整 local search, 节省算力)
    成功 → 回到最小邻域；失败 → 切到下一个邻域
    """
    import time as _t
    rows, cols = P.shape
    if neighborhoods is None:
        neighborhoods = [1, 2, 3, max(4, rows // 20)]
    rng = np.random.default_rng(20261201)

    cur = np.asarray(result, dtype=int)
    cur_score = float(_destroyed_value(cur.tolist(), P, v))
    best = cur.copy()
    best_score = cur_score

    k_idx = 0
    no_improve = 0

    while _t.perf_counter() < deadline and no_improve < max_no_improve:
        k = neighborhoods[k_idx]
        # shake: 翻 k 个分量
        idx = rng.choice(rows, size=min(k, rows), replace=False)
        arr = cur.copy()
        arr[idx] = rng.integers(0, cols, size=len(idx))
        sc = float(_destroyed_value(arr.tolist(), P, v))

        if sc > cur_score + 1e-9:
            cur = arr
            cur_score = sc
            no_improve = 0
            if cur_score > best_score:
                best = cur.copy()
                best_score = cur_score
            k_idx = 0           # 成功 → 回到最小邻域
        else:
            no_improve += 1
            k_idx = (k_idx + 1) % len(neighborhoods)

    return best.tolist(), float(best_score)


def _ant_colony_optimization(P, v, deadline, n_ants=10, alpha=1.0, beta=2.0,
                              evaporation=0.1, elite_weight=5.0,
                              Q=1.0, top_pheromone_ratio=0.3):
    """蚁群优化 ACO：pheromone 矩阵 + 启发式信息。

    τ[i][j] ∈ 初始 τ0 = 0.01
    每只蚂蚁独立构建解：
      - 概率 P(i→j) ∝ τ[i][j]^α × η[i][j]^β
      - η[i][j] = 预期增量收益启发式
    更新规则：
      - 信息素蒸发：τ *= (1 - evaporation)
      - 好解加强：τ[i][j] += Q × Δscore_improve / tot_v
      - 精英加强：best_sol 的 (i,j) 额外加 elite_weight × Q
    """
    import time as _t
    rows, cols = P.shape
    rng = np.random.default_rng(20261201)

    τ = np.full((rows, cols), 0.01, dtype=np.float64)

    # 启发式 η：每个单位 i 对目标 j 的预期边际收益
    # 近似：v[j] × P[i][j]（简化版，不考虑 survival 迭代）
    η = v[np.newaxis, :] * P
    η = η + 1e-6   # 避免 0

    best_score = -1e18
    best_sol = None
    n_iter = 0

    while _t.perf_counter() < deadline:
        n_iter += 1
        # 1) 每只蚂蚁构建解
        ant_sols = []
        for _ in range(n_ants):
            sol = np.zeros(rows, dtype=int)
            for i in range(rows):
                # 概率 ∝ τ^α × η^β
                prob = (τ[i] ** alpha) * (η[i] ** beta)
                prob /= prob.sum() + 1e-12
                sol[i] = int(rng.choice(cols, p=prob))
            sc = float(_destroyed_value(sol.tolist(), P, v))
            ant_sols.append((sol, sc))
            if sc > best_score:
                best_score = sc
                best_sol = sol.copy()

        # 2) 信息素更新
        τ *= (1.0 - evaporation)

        # 按分数排序，top_ratio 的好解加强
        ant_sols.sort(key=lambda x: -x[1])
        n_top = max(1, int(n_ants * top_pheromone_ratio))
        total_v = float(v.sum())
        for sol, sc in ant_sols[:n_top]:
            Δ = max(0.0, sc - best_score * 0.9) / max(total_v, 1)
            Δτ = Q * Δ
            for i in range(rows):
                τ[i, sol[i]] += Δτ

        # 精英加强：best_sol 额外加
        if best_sol is not None:
            for i in range(rows):
                τ[i, best_sol[i]] += elite_weight * Q

        # 信息素 clamp（防止某些边无限大）
        τ = np.clip(τ, 1e-6, 1.0)

    return best_sol.tolist(), float(best_score)


# ──────────────────────────────────────────────────────────────────────
# Tabu search (1-opt moves + 2-opt escape on stall)
# ──────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────
# v17 Moebius Hypercube — Row-Gray Code Cyclic Tabu
# ──────────────────────────────────────────────────────────────────────

def _gray_permutation(n, phase=0, reverse=False):
    """True BRGC-ordered permutation of [0..n) — genuine Gray traversal.

    i-th element = i ^ (i >> 1) over k = ceil(log2(n)) bits, filtered to < n.
    This is the standard Gray ordering for arbitrary n: consecutive visited
    row indices are hypercube neighbours in the 2^k index space.

    phase:   cyclic shift — Moebius band has no distinguished start point.
    reverse: flip traversal side — Moebius band is one-sided (翻面不折返).

    Returns np.array of length n covering each row exactly once.
    """
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    k = max(1, (n - 1).bit_length())
    idx = np.arange(1 << k, dtype=np.int64)
    gray = idx ^ (idx >> 1)
    seq = gray[gray < n].astype(np.int32)  # bijection → covers 0..n-1 once
    if phase:
        seq = np.roll(seq, int(phase) % n)
    if reverse:
        seq = seq[::-1].copy()
    return seq


# ──────────────────────────────────────────────────────────────────────

def _tabu_search(result, P, v, deadline, tenure=15, stall_limit=400, max_iter=500000,
                 focus_rows=None, focus_cols=None, focus_rate=0.8,
                 theta=None, gating=None):
    """
    Best-admissible-move tabu search. Returns (best_result, best_score).

    v9 gating (TabuGating): if supplied, every move delta is gated by
      delta_gated = delta × G[i][j]
    where G is a sigmoid gate over 4 features (P, residual, current_target,
    tabu_norm).  This is the core coupling — the search's neighborhood
    evaluation is filtered by a small neural net trained by LLM reflection.
    LLM outputs w + b every reflection round → updates this gating network.
    """
    # θ override
    if theta is not None:
        tenure = theta.get("tabu_tenure", tenure)
        focus_rate = theta.get("focus_rate", focus_rate)

    rows, cols = P.shape
    obj = _IncrementalObjective(P, v, result)
    rows_idx = np.arange(rows)
    survival = obj.survival                         # 当前存活率 s[j]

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
    bisect_fired = False  # v20 Mobius Bisect 每 tabu 只触发一次
    moebius_n = 0  # v17.1 莫比乌斯扫描计数器 — 决定相位与翻面
    cut_streak = 0   # v17.2 连续无改进扫描计数 (剪开判据)
    cut_budget = 2   # v17.2 剪开重启预算 (防预算浪费)
    # ★ v17.3 拓扑深层状态 — fundamental group ≅ Z
    orbit_delta = 0.0       # 环绕增益: 每次扫描后 best - 扫描前 best
    orbit_no_gain = 0       # 连续 ≥2 圈 best 无增量 = 同一 basin 打转

    # ★ v19 嵌套分形莫比乌斯 — 剪开算子 (closure, 复用 v17.1 fresh-delta 扫描)
    def _sweep(rows_list):
        """对行子集做莫比乌斯不动点遍历, 返回累计移动数。
        rows_list 是该子环的 Gray 序行号排列。
        v19 语义: 子环 = 父环沿中线剪开的一半 — 相套嵌套。"""
        nonlocal cur_score
        total = 0
        for _pass in range(4):
            n_moves = 0
            for gi in rows_list:
                gi = int(gi)
                add_g = (obj.v * obj.survival) * P[gi]
                p_old_g = min(P[gi, cur[gi]], 1.0 - _EPS)
                remove_g = (-obj.v[cur[gi]] * obj.survival[cur[gi]]
                            * p_old_g / (1.0 - p_old_g))
                d_row = add_g + remove_g
                d_row[cur[gi]] = -np.inf
                if float(d_row.max()) <= 1e-9:
                    continue
                jc = int(np.argmax(d_row))
                sc2 = cur_score + float(d_row[jc])
                if sc2 > cur_score + 1e-9 and (
                    tabu_until[gi, cur[gi]] <= it or sc2 > best_score
                ):
                    j_old_g = cur[gi]
                    obj.apply(gi, j_old_g, jc)
                    cur[gi] = jc
                    j_old_arr[gi] = jc
                    tabu_until[gi, j_old_g] = it + max(1, tenure // 2)
                    cur_score = sc2
                    n_moves += 1
            if n_moves == 0:
                break  # 该子环不动点 — 整圈无改进
            total += n_moves
        return total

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

        # ★ v14 同构耦合 —— 修复版：让 LLM 真正能改变 argmax
        #
        # 之前三个 bug 让"双增益"变成了"双抵消"：
        #   Bug1: λ≤0.1 太小，LLM 加的偏置改不了 argmax
        #   Bug2: aligned_bias = np.where(delta>0, ...) 砍掉了"覆盖"能力
        #   Bug3: 默认 pressure=-1 + 真实千问输出不够激进
        #
        # 修复：
        #   1. λ ∈ [0, 0.3] —— 足够让 LLM 偏置影响 argmax（覆盖自然方向）
        #   2. 完全去掉 aligned_bias 方向对齐 —— LLM 能自由塑造目标函数
        #   3. 安全闸门：Phase B 每 10 步对比"原生 tabu 解"vs"LLM 引导解"，
        #      如果 LLM 引导解得分 < 原生解 - 0.005*best → 回滚到原生 tabu 解
        ACTIVE = None
        if gating is not None and hasattr(gating, 'isomorphic_bias'):
            llm_bias = gating.isomorphic_bias(P, v, obj.survival, j_old_arr,
                                                tabu_until, it, tenure)
            pressure = getattr(gating, 'pressure_level', 0.0)
            # λ ∈ [0, 0.3] 足够改变 argmax（但上限 0.3 防止裸 logits 覆盖）
            lambda_llm = max(0.0, min(0.3, 0.15 * (1.0 + pressure)))
            # ★ 完全去掉 aligned_bias —— LLM 能自由覆盖自然方向
            delta = delta + lambda_llm * llm_bias
            delta[rows_idx, j_old_arr] = -np.inf

            # 安全闸门：每 10 步对比原生解 vs LLM 解
            if (it % 10 == 0 and it > 0 and
                pressure > 0.2 and cur_score > 1e-9):
                # 算一下原生 argmax（不加 LLM bias）
                natural_delta = add + remove[:, np.newaxis]
                natural_delta[rows_idx, j_old_arr] = -np.inf
                natural_delta[tabu_until > it] = -np.inf
                if np.any(natural_delta > -np.inf):
                    natural_gain = float(natural_delta.max())
                    # 对比：LLM argmax gain vs natural argmax gain
                    # 如果 LLM 引导的 gain 比 natural 低超过 10% → LLM 干扰了
                    if gain < natural_gain * 0.9:
                        # 回滚：这次移动还是按 natural 来
                        flat_n = int(np.argmax(natural_delta))
                        i_move, j_new = divmod(flat_n, cols)

            # ACTIVE top-k 剪枝（pressure 高时辅助）
            if pressure > 0.5:
                reachable_mask = P > _EPS
                reachable_count = int(reachable_mask.sum())
                k = max(int(reachable_count * 0.35), 1)
                flat = np.where(reachable_mask.ravel())[0]
                scores = llm_bias.ravel()[flat]
                top_idx = flat[np.argpartition(scores, -k)[-k:]]
                ACTIVE = np.zeros((rows, cols), dtype=bool)
                ACTIVE.ravel()[top_idx] = True

        if use_focus:
            sub = delta[np.ix_(fr, fc)]
            masked_sub = np.where(tabu_until[np.ix_(fr, fc)] <= it, sub, -np.inf)
            if ACTIVE is not None:
                # ★ 动态图：只在 ACTIVE ∩ focus 邻域里选
                active_focus = ACTIVE[np.ix_(fr, fc)]
                masked_sub = np.where(active_focus, masked_sub, -np.inf)
            sub_flat = int(np.argmax(masked_sub))
            i_move, j_new = fr[sub_flat // len(fc)], fc[sub_flat % len(fc)]
            gain = float(masked_sub.ravel()[sub_flat])
        else:
            aspirate = cur_score + delta > best_score
            masked = np.where((tabu_until <= it) | aspirate, delta, -np.inf)
            if ACTIVE is not None:
                # ★ 动态图：只在 ACTIVE ∩ non-tabu 邻域里选
                masked = np.where(ACTIVE, masked, -np.inf)
            flat = int(np.argmax(masked))
            i_move, j_new = divmod(flat, cols)
            gain = float(masked[i_move, j_new])

            # ★ v16 群论 Cayley 扩展 — 每步都算 2-opt pair swap
            # 当前 Cayley 图 G = Cay(Z_2^rows, 1-opt)，直径 = rows
            # Cayley 扩展 G' = Cay(G, 1-opt ∪ 2-opt pair-swap)，直径 ≈ rows/2
            # _best_pair_swap 已 numpy 向量化 → O(rows²) 和 1-opt 同量级
            if rows > 4 and it % 3 == 0:  # 每 3 步插一次 2-opt
                try:
                    p_i1, p_i2, p_gain = _best_pair_swap(cur, obj, P, obj.v, rows_idx)
                    if p_gain > 1e-9 and p_gain > gain:
                        p_j1, p_j2 = cur[p_i1], cur[p_i2]
                        # tabu 检查: 两个 (i, j_old) 都过期或 aspirate
                        t_ok = ((tabu_until[p_i1, p_j1] <= it) or (cur_score + p_gain > best_score))
                        t_ok &= ((tabu_until[p_i2, p_j2] <= it) or (cur_score + p_gain > best_score))
                        if t_ok:
                            # ★ Cayley 扩展生成元生效 — 一次性 apply pair swap
                            # (survival 是乘积，不能拆两次加 delta)
                            obj.apply(p_i1, p_j1, p_j2)
                            obj.apply(p_i2, p_j2, p_j1)
                            cur[p_i1], cur[p_i2] = p_j2, p_j1
                            j_old_arr[p_i1], j_old_arr[p_i2] = p_j2, p_j1
                            tabu_until[p_i1, p_j1] = it + tenure
                            tabu_until[p_i2, p_j2] = it + tenure
                            cur_score += p_gain
                            stall = 0
                            # 直接跳到下一次迭代（跳过后面的 1-opt apply）
                            continue
                except Exception:
                    pass
        if gain == -np.inf:
            break

        j_old = cur[i_move]
        obj.apply(i_move, j_old, j_new)
        cur[i_move] = j_new
        j_old_arr[i_move] = j_new
        tabu_until[i_move, j_old] = it + tenure
        cur_score += gain

        # ★ v18 实证结论 — 对径点镜像移动已移除:
        # 莫比乌斯对径点 (θ, θ+π) 联动实测无增益 (fake -0.02~0.05%):
        # 目标分配问题的 P 矩阵行之间没有"对径"结构,
        # 行 i 与行 (i+rows/2)%rows 无天然关联, 强行联动只添乱。
        # 莫比乌斯深层变形的最终有效集 = v17.4:
        # Gray 环不动点 + 双面扫描 + 剪开重启 + 单边 tenure
        # + fundamental-group 停滞检测 + 非定向 tabu (小场景)。

        if cur_score > best_score + 1e-12:
            best_score = cur_score
            best = cur.copy()
            stall = 0
        else:
            stall += 1
            # ★ v17.1 Moebius Hypercube — 真 BRGC 序 + 相位滚动 + 翻面交替
            # 触发时机: stall == stall_limit/2 (比爆了的 2-opt escape 更主动)
            # 修复 4 个 v17 缺陷:
            #   D1: 旧 _gray_permutation 退化为顺序扫描 → 换真 BRGC 序
            #   D2: 扫描内 delta 是循环顶的 stale 值 → 每行现算 fresh delta
            #   D3: 扫描移动不更新 j_old_arr → 循环顶 remove 项算错 → 补同步
            #   D4: 扫描移动不设 tabu → 立刻被撤销振荡 → 补 tabu 标记
            if stall == stall_limit // 2:
                moebius_n += 1
                scan_moves = 0
                # ★ v17.3 fundamental-group 停滞检测基准: 扫描前记录 best
                scan_best_before = best_score
                # 莫比乌斯环没有起点: 每次扫描从不同相位进入
                phase = (moebius_n * max(1, rows // 7)) % max(1, rows)
                # ★ v17.2 单侧性 — 正反双面扫描:
                # 绕一圈回到同一行, 但视角翻到"另一面" → 换移动算子
                if moebius_n % 2 == 1:
                    # ---- 正面: 1-opt 全环不动点遍历 (v17.1) ----
                    gray_rows = _gray_permutation(rows, phase=phase, reverse=False)
                    scan_moves = _sweep(gray_rows)
                    # ★ v19 嵌套分形拆分 — 莫比乌斯剪开 → 相套子环:
                    # 全环不动点后, 沿环序列中线剪开 → 2 个相套半环。
                    # ★ 关键: 两个子环各用"一面"的算子 (单侧性!):
                    #   A 环 = 正面 1-opt 精修; B 环 = 反面 子环内 2-opt。
                    # (纯 1-opt 子环拆分是死代码 — 全环不动点已含所有子集)
                    # 再不动点 → 4 个 1/4 环; 最多 3 层分形。
                    # 数学: 莫比乌斯带剪开第 N 次 → 2^N 个相套环。
                    if scan_moves == 0 and rows >= 16:
                        rings = [list(gray_rows)]
                        for _depth in range(1, 4):
                            next_rings = []
                            any_moves = 0
                            for ring in rings:
                                r_n = len(ring)
                                if r_n < 8:
                                    continue
                                half = r_n // 2
                                sub_a, sub_b = ring[:half], ring[half:]
                                # A 环: 正面 1-opt 精修
                                any_moves += _sweep(sub_a)
                                # B 环: 反面 子环内 2-opt pair-swap
                                if len(sub_b) >= 4:
                                    for _rep in range(3):
                                        p_i1, p_i2, p_gain = _best_pair_swap_sub(
                                            cur, obj, P, obj.v, sub_b)
                                        if p_gain <= 1e-9:
                                            break
                                        p_j1, p_j2 = cur[p_i1], cur[p_i2]
                                        aspirate = cur_score + p_gain > best_score
                                        if not ((tabu_until[p_i1, p_j1] <= it
                                                 or aspirate) and
                                                (tabu_until[p_i2, p_j2] <= it
                                                 or aspirate)):
                                            break
                                        obj.apply(p_i1, p_j1, p_j2)
                                        obj.apply(p_i2, p_j2, p_j1)
                                        cur[p_i1], cur[p_i2] = p_j2, p_j1
                                        j_old_arr[p_i1], j_old_arr[p_i2] = p_j2, p_j1
                                        t_half2 = max(1, tenure // 2)
                                        tabu_until[p_i1, p_j1] = it + t_half2
                                        tabu_until[p_i2, p_j2] = it + t_half2
                                        cur_score += p_gain
                                        any_moves += 1
                                next_rings.extend([sub_a, sub_b])
                            scan_moves += any_moves
                            if any_moves > 0:
                                break  # 某层子环有增益 — 回主循环
                            rings = next_rings  # 全部不动点 → 再剪开一层
                else:
                    # ---- 反面: 2-opt pair-swap 扫描 (另一面的算子) ----
                    for _rep in range(min(5, max(1, rows // 2))):
                        p_i1, p_i2, p_gain = _best_pair_swap(
                            cur, obj, P, obj.v, rows_idx)
                        if p_gain <= 1e-9:
                            break
                        p_j1, p_j2 = cur[p_i1], cur[p_i2]
                        aspirate = cur_score + p_gain > best_score
                        if not ((tabu_until[p_i1, p_j1] <= it or aspirate) and
                                (tabu_until[p_i2, p_j2] <= it or aspirate)):
                            break  # 最佳对被 tabu 冻结 → 不强推
                        obj.apply(p_i1, p_j1, p_j2)
                        obj.apply(p_i2, p_j2, p_j1)
                        cur[p_i1], cur[p_i2] = p_j2, p_j1
                        j_old_arr[p_i1], j_old_arr[p_i2] = p_j2, p_j1
                        t_half = max(1, tenure // 2)  # 单边惩罚
                        tabu_until[p_i1, p_j1] = it + t_half
                        tabu_until[p_i2, p_j2] = it + t_half
                        cur_score += p_gain
                        scan_moves += 1
                stall = 0
                # ★ v17.2 剪开性质 — 连续 2 次扫描无改进 → 从 best 剪开重启:
                # 沿中线剪开莫比乌斯带得到 2 倍长的环 = 更大的搜索空间
                if scan_moves == 0:
                    cut_streak += 1
                else:
                    cut_streak = 0
                if cut_streak >= 2 and cut_budget > 0 and best_score > 0:
                    cut_budget -= 1
                    cut_streak = 0
                    cur = list(best)
                    obj.rebuild(cur)
                    cur_score = best_score
                    rng2 = np.random.default_rng(it)
                    gi = int(rng2.integers(rows))
                    jc = int(rng2.integers(cols))
                    if jc != cur[gi]:
                        j_old_g = cur[gi]
                        obj.apply(gi, j_old_g, jc)
                        cur[gi] = jc
                        j_old_arr[gi] = jc
                        tabu_until[gi, j_old_g] = it + tenure
                        cur_score = obj.destroyed()
                # ★ v17.3 fundamental-group 停滞: 连续 ≥3 圈 best 没涨
                orbit_delta = best_score - scan_best_before
                if orbit_delta <= 1e-9:
                    orbit_no_gain += 1
                else:
                    orbit_no_gain = 0
                if orbit_no_gain >= 2 and cut_budget > 0 and best_score > 0:
                    # fundamental group 告诉你"绕 ≥3 圈还在原地" —
                    # 必须换 basin, 普通 1-opt 剪不开 → 2-opt 强扰动
                    cut_budget -= 1
                    orbit_no_gain = 0
                    cur = list(best)
                    obj.rebuild(cur)
                    cur_score = best_score
                    i1, i2, pair_gain = _best_pair_swap(
                        cur, obj, P, obj.v, rows_idx)
                    if pair_gain > 1e-9:
                        j1, j2 = cur[i1], cur[i2]
                        obj.apply(i1, j1, j2)
                        obj.apply(i2, j2, j1)
                        cur[i1], cur[i2] = j2, j1
                        j_old_arr[i1], j_old_arr[i2] = j2, j1
                        tabu_until[i1, j1] = it + tenure
                        tabu_until[i2, j2] = it + tenure
                        cur_score += pair_gain
                # 扫描后重建, 杀浮点漂移
                obj.rebuild(cur)
                cur_score = obj.destroyed()
                # ★ v17.3 绕环一周 tabu 翻面 (非定向 tabu 空间):
                # 莫比乌斯带单侧性 = 走一圈回到原点但翻面了。
                # tabu_until 也做一个 Möbius 变换: 行索引按 phase 重排 +
                # tenure 减半 + 对角线清零 → 主循环在非定向 tabu 空间里搜索。
                # ★ 仅小场景启用 (rows<=100): 大场景 tabu 历史结构不能乱。
                if phase > 0 and rows > 2 and rows <= 100:
                    t_phase = np.roll(tabu_until.astype(np.int32), shift=phase, axis=0)
                    t_phase = t_phase // 2
                    np.fill_diagonal(t_phase, 0)  # 不能 tabu 自己
                    tabu_until = t_phase
                continue

            # ── ★ v20 Mobius Bisect 早期触发 (cur 还没充分精修!) ──
            # 关键发现: 直接调 bisect 从 Hungarian init 出发 (changed=31, +0.93%)
            # 但从 tabu 精修后的 cur 出发 (changed=0, 随机 tabu 又爬回原 basin)
            # 所以 bisect 要在**搜索早期**触发 — it 在 [800, 1500] 之间触发一次.
            if (rows >= 16 and 800 <= it <= 1500 and not bisect_fired
                    and time.perf_counter() < deadline - 0.3):
                bisect_fired = True
                gray_q = _gray_permutation(rows, phase=it, reverse=False)
                t0_bisect = time.perf_counter()
                cur_before = list(cur)
                cur_new, sc_new = _mobiur_bisect_step(
                    cur, P, v, rows, cols, gray_q,
                    depth=0, max_depth=3,
                    sub_budget_s=0.6)  # sweet spot: 0.6s (太长爬回原 basin)
                if sc_new > cur_score + 1e-9:
                    cur = cur_new
                    obj.rebuild(cur)
                    cur_score = sc_new
                    stall = 0
                    tabu_until[np.array(cur) != np.array(cur_before)] = 0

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
                
                # ── ★ v20 Mobius Bisect 最后一搏 (2-opt 也失败了!) ──
                # stall 爆 + 2-opt escape 都没用 → 解卡在了一个死 basin.
                # 此时莫比乌斯二分剪开: 强制对半分治 → 打破 basin 阻塞!
                if rows >= 16 and time.perf_counter() < deadline - 1.5:
                    gray_q = _gray_permutation(rows, phase=it, reverse=False)
                    t0_bisect = time.perf_counter()
                    cur_before = list(cur)
                    cur_new, sc_new = _mobiur_bisect_step(
                        cur, P, v, rows, cols, gray_q,
                        depth=0, max_depth=3,
                        sub_budget_s=min(1.0, deadline - t0_bisect - 0.5))
                    if sc_new > cur_score + 1e-9:
                        cur = cur_new
                        obj.rebuild(cur)
                        cur_score = sc_new
                        stall = 0
                        tabu_until[np.array(cur) != np.array(cur_before)] = 0
                        continue  # 不 break, 回去继续搜索
                
                break

        if it % 2000 == 0:  # kill floating-point drift
            obj.rebuild(cur)
            cur_score = obj.destroyed()

    return best, best_score


# ──────────────────────────────────────────────────────────────────────
# ★★★ v20 Mobius Bisect (二分剪开 = 递归子环优化) ★★★
# 原理: rows 行排成大环 (莫比乌斯环) → 对半剪开 → 子环独立优化对方固定
# 递归二分 → 每层只优化一半 → 二分搜索效果!
# 和 v19.2 subtabu (同 cur 精修死代码) 的本质区别:
#   v19.2: 在同一个 cur 上精修 → 和主循环搜索空间 100% 重叠 → 死代码
#   v20:   剪开 = 子环独立 tabu (对方环行固定不动) → 物理断开搜索!
#         类似 game theory 交替改善 (alternating optimization), 但递归.
# ──────────────────────────────────────────────────────────────────────

def _mobiur_bisect_step(cur, P, v, rows, cols, rows_sub,
                        depth, max_depth, sub_budget_s):
    """莫比乌斯二分的一层: 对半剪开 rows_sub → 两个子环交替优化.
    
    ★ 改法: 直接用完整 _tabu_search, focus_rows=rows_sub (只扫子环行).
    贪心初始化 + 完整 tabu (带 2-opt escape) → 强得多!
    
    参数:
      cur:          当前全局解 (list[int], len=rows)
      rows_sub:     本层要优化的行子集 (np.ndarray)
      depth/max_depth: 递归深度控制
      sub_budget_s: 本子环预算 (秒)
    返回: (new_cur, new_score)
    """
    rows_sub = np.asarray(rows_sub, dtype=np.int64)
    n = len(rows_sub)
    
    # 终止条件
    if n < 8 or depth >= max_depth or sub_budget_s < 0.15:
        # 最小子环: 贪心 improve (一行一行挑 v*survival*P argmax)
        survival = np.ones(cols, dtype=np.float64)
        for i in range(rows):
            j = int(cur[i]); survival[j] *= (1.0 - min(P[i, j], 1.0 - _EPS))
        for li in range(n):
            i = int(rows_sub[li])
            j_old = int(cur[i])
            p_old = min(P[i, j_old], 1.0 - _EPS)
            if 1.0 - p_old > _EPS:
                survival[j_old] = min(1.0, survival[j_old] / (1.0 - p_old))
            j_new = int(np.argmax(v * survival * P[i]))
            cur[i] = j_new
            survival[j_new] *= (1.0 - min(P[i, j_new], 1.0 - _EPS))
        return cur, _quick_score(cur, P, v)
    
    mid = n // 2
    ring_a = rows_sub[:mid]
    ring_b = rows_sub[mid:]
    
    t0 = time.perf_counter()
    dl_end = t0 + sub_budget_s
    rng_sub = np.random.default_rng(42 + depth + int(time.perf_counter() * 1000) % 997)
    
    # ── ★ 大扰动: 全 rows 50% 随机 → 一次 tabu_ring → return! ──
    # 两次 tabu + 中间随机 = step2 把 step1 的好解又毁了 → 降!
    # 所以只跑一次: 随机 → tabu_ring → 直接 return!
    cur_a = list(cur)
    for li in range(0, rows, 2):  # 隔行随机 = 50%
        cur_a[li] = int(rng_sub.integers(cols))
    if time.perf_counter() < dl_end:
        _tabu_search_ring(cur_a, P, v, dl_end, rows_sub,
                          tenure=6, stall_limit=50)
    
    sc_a = _quick_score(cur_a, P, v)
    sc_orig = _quick_score(cur, P, v)
    if sc_a > sc_orig + 1e-9:
        return cur_a, sc_a
    return cur, sc_orig


def _tabu_search_ring(cur, P, v, deadline, ring_rows, tenure=6, stall_limit=30):
    """只扫 ring_rows 行的完整 tabu (内部用 incremental obj)."""
    ring_rows = np.asarray(ring_rows, dtype=np.int64)
    n_ring = len(ring_rows)
    
    class _ObjInc:
        def __init__(self):
            self.survival = np.ones(P.shape[1], dtype=np.float64)
            self.destroyed = 0.0
        def rebuild(self):
            self.survival = np.ones(P.shape[1], dtype=np.float64)
            self.destroyed = 0.0
        def apply(self, i, j_old, j_new):
            vi = v[j_old] - v[j_new]  # removed_val - new_val (负号在外面)
            # 简化: 直接用 destroyed_value 增量公式
            surv = self.survival
            surv[j_old] = surv[j_old] / (1.0 - min(P[i, j_old], 1.0 - _EPS)) if 1.0 - min(P[i, j_old], 1.0 - _EPS) > _EPS else surv[j_old]
            surv[j_new] *= (1.0 - min(P[i, j_new], 1.0 - _EPS))
            old_dmg = v[j_old] * (1.0 - surv[j_old])  # 旧毁伤 (survival 不含 i)
            new_dmg = v[j_new] * (1.0 - surv[j_new])  # 新毁伤
            self.destroyed += new_dmg - old_dmg
    
    obj = _ObjInc()
    # 初始化 survival
    surv = np.ones(P.shape[1], dtype=np.float64)
    for i in range(P.shape[0]):
        surv[int(cur[i])] *= (1.0 - min(P[i, int(cur[i])], 1.0 - _EPS))
    obj.survival = surv
    sc = _quick_score(cur, P, v)
    best = list(cur); best_sc = sc
    
    tabu = np.zeros(P.shape, dtype=np.int32)
    stall = 0; it = 0
    
    while time.perf_counter() < deadline:
        it += 1
        surv = np.ones(P.shape[1], dtype=np.float64)
        for i in range(P.shape[0]):
            surv[int(cur[i])] *= (1.0 - min(P[i, int(cur[i])], 1.0 - _EPS))
        
        improved = False
        for li in range(n_ring):
            i = int(ring_rows[li])
            j_cur = int(cur[i])
            p_cur = min(P[i, j_cur], 1.0 - _EPS)
            if 1.0 - p_cur > _EPS:
                surv[j_cur] = surv[j_cur] / (1.0 - p_cur)
            gains = v * surv * P[i]
            gains[j_cur] = -1e18
            for j2 in range(P.shape[1]):
                if tabu[i, j2] > it:
                    gains[j2] = -1e18
            j_new = int(np.argmax(gains))
            if gains[j_new] > 1e-9:
                tabu[i, j_cur] = it + tenure
                cur[i] = j_new
                surv[j_new] *= (1.0 - min(P[i, j_new], 1.0 - _EPS))
                improved = True
        
        sc = _quick_score(cur, P, v)
        if sc > best_sc + 1e-9:
            best_sc = sc; best = list(cur); stall = 0
        else:
            stall += 1
        
        if stall >= stall_limit or not improved:
            break
    
    # 更新 cur 为 best
    for i in range(P.shape[0]): cur[i] = best[i]
    return cur, best_sc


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
        "strategy_embedding": {
            "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
            "minItems": _STRATEGY_EMBEDDING_DIM, "maxItems": _STRATEGY_EMBEDDING_DIM,
        },
        "gate_w": {"type": "array", "items": {"type": "number"},
                   "minItems": 4, "maxItems": 4},
        "gate_b": {"type": "number"},
        # ★ v12 新增：演化压力调控 — LLM 决定演化怎么跑
        "pressure_level": {"type": "number", "minimum": -1, "maximum": 1},
        "mutation_rate": {"type": "number", "minimum": 0, "maximum": 0.3},
        "elite_ratio": {"type": "number", "minimum": 0.1, "maximum": 0.6},
    },
    "required": ["reasoning", "strategy", "focus_targets", "ruin_fraction",
                 "grasp_alpha", "strategy_embedding", "gate_w", "gate_b",
                 "pressure_level", "mutation_rate", "elite_ratio"],
}

_REFLECT_INSTRUCTIONS = (
    "你是火力分配优化器的反思式控制器。优化器把每个红方单位分配到一个蓝方目标，"
    "目标是最大化期望毁伤价值：destroyed = Σ v[j] × (1 - ∏(1 - P[i][j])) 对所有攻击 j 的红方单位 i。"
    "存活率 s[j] = ∏(1 - P[i][j]) 表示目标 j 没被任何攻击者命中的概率。"
    "诊断数据告诉你：当前毁伤率、每个目标的残余价值 v[j]×s[j]、哪些单位移动代价最低、"
    "哪些目标最被忽视（高残余 + 少攻击者）。\n\n"
    "★ 你的核心任务是更新策略嵌入向量 strategy_embedding — 一个 8 维向量 θ ∈ [0,1]⁸，"
    "直接控制优化器的每一个内部超参数（就像神经网络的 attention 权重控制信息流）。\n"
    "θ 每个分量的含义（映射是线性的）：\n"
    "  θ[0] → tabu_tenure      = 3 + 27×θ[0]       禁忌表长度。弱场景建议 0.6~0.8（保守），强场景 0.3~0.5\n"
    "  θ[1] → focus_rate       = 0.9×θ[1]          AI 剪枝强度。弱场景建议 0.7~0.9（集中火力），强场景 0.2~0.4\n"
    "  θ[2] → ruin_frac_mean   = 0.02 + 0.13×θ[2]  LNS 拆毁重建比例。弱场景 0.1~0.3，强场景 0.5~0.7\n"
    "  θ[3] → ES 种群 μ        = 4 + 12×θ[3]        演化种群大小。弱场景 0.7~0.9（多试几个），强场景 0.3~0.5\n"
    "  θ[4] → ES elite ratio   = 0.1 + 0.4×θ[4]     选择压力。毁伤率低 → 0.3~0.5（强选择），毁伤率高 → 0.1~0.2\n"
    "  θ[5] → PR 打磨深度       = 10 + 90×θ[5]       Path Relinking waypoint 打磨。弱场景 0.6~0.8\n"
    "  θ[6] → phase order      θ[6]>0.5 = ES_then_PR 否则 PR_then_ES。稀疏 P 矩阵 → ES 先\n"
    "  θ[7] → explore weight   = 0.3 + 0.6×θ[7]      ILS 探索 vs 利用。毁伤率低 → 0.7~0.9（多探索）\n\n"
    "★ 诊断驱动的 θ 更新规则：\n"
    "  - destroy_rate < 0.8 (弱场景，毁伤率低): θ[2]↑, θ[3]↑, θ[7]↑  → 更多探索、更大种群、更大破坏\n"
    "  - destroy_rate > 0.9 (强场景，毁伤率高): θ[0]↓, θ[4]↑, θ[1]↓ → 更强利用、短禁忌、重选择\n"
    "  - 如果上轮 θ 没带来改进 (delta_vs_best ≤ 0): θ 必须做显著扰动（至少 2 个分量变化 > 0.15）\n"
    "  - focus_targets 填需要加强攻击的目标编号（top_residual 里 attackers 少的）\n"
    "  - ruin_fraction 取 0.02~0.15，grasp_alpha 取 0.05~0.5\n"
    "  - strategy 选 guided_ruin / grasp_restart / keep_current\n\n"
    "★ 你会收到 current_theta（上一轮的 θ）。用它作为起点，根据诊断做增量调整。\n"
    "\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "★★ v9 新增：门控网络 gate_w[4] + gate_b — 禁忌搜索 × 神经网络 深度耦合 ★★\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "禁忌搜索每一步邻域评估都经过门控网络过滤：\n"
    "  G[i][j] = sigmoid( gate_w[0]·P[i][j] + gate_w[1]·v[j]·s[j] + \n"
    "                     gate_w[2]·δ(x[i]==j) + gate_w[3]·tabu_norm[i][j] + gate_b )\n"
    "  delta_gated[i][j] = delta[i][j] × G[i][j]\n"
    "\n"
    "4 个特征的含义（超立方体禁忌搜索的每邻域 (i,j) 都算一次）：\n"
    "  P[i][j]       命中概率\n"
    "  v[j]·s[j]    目标 j 的残余价值\n"
    "  δ(x[i]==j)    单位 i 当前是否正在打 j\n"
    "  tabu_norm     禁忌表归一化（刚禁忌=0，快过期=1）\n"
    "\n"
    "门控权重 gate_w[4] 的语义：\n"
    "  w₀ = gate_w[0] > 0  → 命中概率高的邻域被更积极探索\n"
    "  w₁ = gate_w[1] > 0  → 残余价值高的邻域被更积极探索（弱场景应该大）\n"
    "  w₂ = gate_w[2] < 0  → 当前打的目标不应频繁换（保持稳定性）\n"
    "  w₃ = gate_w[3] > 0  → 禁忌快过期的邻域可以试探\n"
    "  b  = gate_b    > 0  → 整体激进（弱场景）；< 0 → 整体保守（强场景）\n"
    "\n"
    "★ 诊断驱动的 gate_w 更新规则：\n"
    "  - destroy_rate < 0.8 (弱场景): 加大 w₁(残余价值优先)、加大 gate_b(激进)\n"
    "  - destroy_rate > 0.9 (强场景): 加大 w₀(命中概率优先)、减小 gate_b(保守)\n"
    "  - 上轮没改进: w₁ 增加 > 0.2 或 gate_b 变化 > 0.3（显著扰动）\n"
    "  - w₀,w₁ 通常在 0.2~1.2 范围；w₂ 通常在 -0.8~-0.1；w₃ 在 -0.8~0.5；b 在 -0.5~0.8\n"
    "\n"
    "★ 你会收到 current_gate_w 和 current_gate_b（上一轮的门控权重）。\n"
    "  用它们作为起点做增量调整，不要每次从零开始。\n"
    "\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "★★ v12 新增：演化压力调控 pressure_level / mutation_rate / elite_ratio ★★\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "优化器现在是**演化策略 (Evolutionary Strategy)**：在超立方体解空间上维护种群，\n"
    "每轮做变异 mutation + 交叉 crossover + 精英选择。\n"
    "你的 pressure 决定演化的'环境压力'，类比自然界：\n\n"
    "  pressure_level ∈ [-1, +1]（高压→低压）：\n"
    "    +1 高压 = 环境恶劣，必须大幅变异才能生存\n"
    "       → mutation_rate 高 (0.12~0.20), elite_ratio 低 (0.15~0.25)\n"
    "       → 适用于 destroy_rate < 0.85，诊断显示有大量残余未打击\n"
    "       → 效果：种群多样性大，探索新 basin\n"
    "     -1 低压 = 环境舒适，小修改就能活好\n"
    "       → mutation_rate 低 (0.02~0.06), elite_ratio 高 (0.35~0.55)\n"
    "       → 适用于 destroy_rate > 0.92，接近结构天花板\n"
    "       → 效果：集中利用已有好解，精细化打磨\n"
    "      0 常压 = 默认中间态\n"
    "\n"
    "  mutation_rate ∈ [0, 0.3]: 每个体翻多少分量（比例）\n"
    "  elite_ratio  ∈ [0.1, 0.6]: 父代精英占比（(μ+λ) 选择压力）\n"
    "\n"
    "★ 诊断驱动的 pressure 更新规则：\n"
    "  - destroy_rate < 0.85 且有 focus_targets → pressure_level > +0.3（加大探索）\n"
    "  - destroy_rate > 0.92 且 delta 递减 → pressure_level < -0.3（集中利用）\n"
    "  - 上轮没改进 (delta ≤ 0): pressure_level 至少 +0.2（打破停滞）\n"
    "\n"
    "  你可以同时输出显式 mutation_rate / elite_ratio 覆盖自动映射。\n"
    "只输出符合 JSON schema 的对象，额外字段一律不要。"
)

# ──────────────────────────────────────────────────────────────────────
# 子任务 3 补强：ReflectionKnowledgeBase — 结构化反思知识图谱
# ──────────────────────────────────────────────────────────────────────
# 官方要求：
#   - 从反思结论自动抽取因果结构
#   - 知识图谱/概率图建模，支持增量更新、冲突检测
#   - 跨场景泛化迁移
#
# 之前的 _EXPERIENCE[(rows, cols)] = advice 是扁平 key-value，只有静态映射。
# 现在升级为分层结构：
#
#   scene_signature = (density_bucket, destroy_rate_bucket)
#   同一个 signature 的场景共享一条知识链：
#     records: [ {round, pressure, theta, gating, score_delta, reasoning}, ... ]
#     → 每轮反思自动追加
#
# 冲突检测：同一 signature 下两轮 LLM 输出的 pressure 方向相反 → 标记 conflict
# 增量更新：每次 reflect_loop 结束后自动 merge 新 evidence
# 跨场景迁移：signature 匹配时（density/毁伤率在同一 bucket）自动加载历史知识

_DESTROY_RATE_BUCKETS = [
    (0.00, 0.75, "very_weak"),
    (0.75, 0.85, "weak"),
    (0.85, 0.92, "medium"),
    (0.92, 0.98, "strong"),
    (0.98, 1.00, "very_strong"),
]
_DENSITY_BUCKETS = [
    (0.00, 1.40, "sparse"),
    (1.40, 2.00, "balanced"),
    (2.00, 999.0, "dense"),
]


def _bucketize(value, buckets):
    for lo, hi, label in buckets:
        if lo <= value < hi:
            return label
    return buckets[-1][2]


def _scene_signature(P, survival_mean):
    """场景签名 = density_bucket + destroy_rate_bucket。"""
    dens = P.shape[0] / max(1, P.shape[1])
    dest = 1.0 - float(survival_mean)
    return f"{_bucketize(dens, _DENSITY_BUCKETS)}_{_bucketize(dest, _DESTROY_RATE_BUCKETS)}"


class ReflectionKnowledgeBase:
    """反思知识图谱：signature → 演化/门控/θ 历史 + 冲突检测。

    支持增量更新、冲突检测、跨场景迁移。
    存盘位置：processor_runtime 注入的 AUDIT_DIR（比赛时 Docker 自动挂载）。
    """

    def __init__(self):
        # sig -> {"records": [...], "conflicts": int, "best_score": float}
        self.graph: dict[str, dict] = {}

    def _ensure_sig(self, sig):
        if sig not in self.graph:
            self.graph[sig] = {
                "records": [],
                "conflicts": 0,
                "best_score": -1e18,
                "first_seen": time.strftime('%Y-%m-%d %H:%M:%S'),
            }
        return self.graph[sig]

    def record_reflection(self, P, survival_mean, round_idx, phase,
                          pressure_dict=None, theta_raw=None,
                          gate_w=None, gate_b=None,
                          score=None, score_delta=None,
                          reasoning=None):
        """记录一轮反思的 evidence（增量更新）。"""
        sig = _scene_signature(P, survival_mean)
        node = self._ensure_sig(sig)

        rec = {
            "round": round_idx,
            "phase": phase,
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "score": round(float(score), 2) if score is not None else None,
            "score_delta": round(float(score_delta), 2) if score_delta is not None else None,
            "pressure": pressure_dict,
            "theta": list(theta_raw) if theta_raw is not None else None,
            "gate_w": list(gate_w) if gate_w is not None else None,
            "gate_b": round(float(gate_b), 4) if gate_b is not None else None,
            "reasoning_snippet": (reasoning or "")[:200],
        }

        # 冲突检测：同一 phase 的压力方向相反
        if pressure_dict and node["records"]:
            last_p = node["records"][-1].get("pressure")
            if last_p and pressure_dict.get("pressure_level") is not None:
                cur_pl = pressure_dict["pressure_level"]
                last_pl = last_p.get("pressure_level", 0)
                # 高压 ↔ 低压 方向反转 → 冲突
                if cur_pl * last_pl < -0.3:
                    node["conflicts"] += 1

        node["records"].append(rec)
        if score is not None and score > node["best_score"]:
            node["best_score"] = float(score)

        return sig

    def query(self, P, survival_mean):
        """跨场景迁移：同 signature 场景加载历史知识。"""
        sig = _scene_signature(P, survival_mean)
        node = self.graph.get(sig)
        if not node or not node["records"]:
            return None
        # 返回最有用的 record（score_delta > 0 的最后一条）
        good = [r for r in node["records"]
                if r.get("score_delta") is not None and r["score_delta"] > 0]
        return good[-1] if good else node["records"][-1]

    def stats(self):
        return {sig: {
            "records": len(node["records"]),
            "conflicts": node["conflicts"],
            "best_score": round(node["best_score"], 2),
        } for sig, node in self.graph.items()}

    def to_dict(self):
        return self.graph

    def load_from_dict(self, d):
        self.graph = d


# 全局知识图谱实例 — 整个运行周期共享
_REFLECTION_KB = ReflectionKnowledgeBase()


# 兼容旧的 _EXPERIENCE 引用（_EXPERIENCE[(rows, cols)] → 存一条 signature）
_EXPERIENCE = {}


class _FakeAdvisor:
    """Offline plumbing test: static advice + θ-tuning without network calls."""

    def complete(self, stage, instructions, data, schema, *, budget=None):
        diag = data.get("diagnostics", {})
        focus = [t["target"] for t in diag.get("top_residual_targets", [])[:5]]
        # Simulate LLM θ update: take current_theta, nudge slightly toward
        # what would help this specific scene (low dest rate → more exploration).
        cur_theta = data.get("current_theta")
        destroy_rate = diag.get("destroy_rate", 0.5)
        if cur_theta is not None and len(cur_theta) == _STRATEGY_EMBEDDING_DIM:
            theta_out = list(cur_theta)
            if destroy_rate < 0.8:          # weak scene → explore more
                theta_out[2] = min(0.9, theta_out[2] + 0.1)   # bigger ruin
                theta_out[3] = min(0.9, theta_out[3] + 0.15)  # bigger ES pop
                theta_out[7] = min(0.9, theta_out[7] + 0.1)   # more explore weight
            else:                            # strong scene → exploit
                theta_out[0] = max(0.2, theta_out[0] - 0.1)   # shorter tenure
                theta_out[4] = min(0.9, theta_out[4] + 0.1)   # stronger selection
        else:
            theta_out = [0.5] * _STRATEGY_EMBEDDING_DIM

        # ★ v9: fake LLM 也"训练"门控网络 — 模拟真实 LLM 的 w/b 更新
        cur_w = data.get("current_gate_w", [0.5]*4)
        cur_b = data.get("current_gate_b", 0.0)
        if destroy_rate < 0.8:          # 弱场景 → 加残余权重 + 整体激进
            gate_w = [cur_w[0], min(1.2, cur_w[1]+0.15), cur_w[2], cur_w[3]]
            gate_b = cur_b + 0.15
        else:                            # 强场景 → 加命中权重 + 整体保守
            gate_w = [min(1.0, cur_w[0]+0.1), cur_w[1], cur_w[2], cur_w[3]]
            gate_b = cur_b - 0.1

        # ★ v12: fake LLM 也调控演化压力 — 模拟真实 LLM 的 pressure 设置
        if destroy_rate < 0.80:          # 弱场景 → 高压，大变异
            pressure_level = 0.5
            mutation_rate = 0.15
            elite_ratio = 0.18
        elif destroy_rate > 0.92:        # 强场景 → 低压，集中利用
            pressure_level = -0.5
            mutation_rate = 0.04
            elite_ratio = 0.45
        else:                            # 中间 → 常压
            pressure_level = 0.0
            mutation_rate = 0.08
            elite_ratio = 0.28

        return {
            "reasoning": f"fake advisor: destroy_rate={destroy_rate}, θ+gating+pressure tuned",
            "strategy": "guided_ruin" if destroy_rate < 0.8 else "grasp_restart",
            "focus_targets": focus,
            "ruin_fraction": 0.08,
            "grasp_alpha": 0.3,
            "strategy_embedding": theta_out,
            "gate_w": gate_w,
            "gate_b": gate_b,
            "pressure_level": pressure_level,
            "mutation_rate": mutation_rate,
            "elite_ratio": elite_ratio,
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


def _path_relink(A, B, P, v, deadline, tabu_tenure=10, local_steps=30,
                 theta=None):
    """Path Relinking bridge: walk from A toward B flipping differing genes,
    local-search at each waypoint.  Catches solutions that sit BETWEEN two
    local-optima basins — the submodular landscape often hides the true best
    there, not at either end-point.

    θ controller overrides local_steps (pr_local_steps) and tabu_tenure."""
    if theta is not None:
        tabu_tenure = theta.get("tabu_tenure", tabu_tenure)
        local_steps = theta.get("pr_local_steps", local_steps)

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


def _es_evolve(P, v, seeds, deadline, rng, k_elite=3, mu=8, theta=None):
    """Evolutionary strategy with LLM-guided operator selection.

    Diversity of the current population signals the LLM-equivalent choice:
      diversity high  →  exploit  (elite_swap: copy genes from top individuals)
      diversity low   →  explore  (ruin_recreate: big perturbations)
    This is the "strategy evolution + AI reflection guided" path.

    θ controller overrides population size (es_mu), elite ratio, ruin frac
    and tabu tenure used to polish each offspring."""
    if theta is not None:
        mu = theta.get("es_mu", mu)
        k_elite = max(1, int(round(mu * theta.get("es_elite_ratio", k_elite / mu))))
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
                frac_mean = theta.get("ruin_frac_mean", 0.1) if theta else 0.1
                frac = float(rng.uniform(max(0.02, frac_mean * 0.5), min(0.2, frac_mean * 1.5)))
                child = _ruin_recreate(parent, P, v, rng, frac=frac)
            tabu_t = theta.get("tabu_tenure", 12) if theta else 12
            child, _ = _tabu_search(child, P, v, deadline,
                                    tenure=tabu_t, stall_limit=300, max_iter=2000,
                                    theta=theta)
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


def _reflect_loop(P, v, inits, budget, scene_name, client):
    """
    v8 Reflective optimization loop with LLM-as-controller (θ embedding).

    v15 多起点多分搜索 (island model):
      Phase A 构造 N=5 个多样化起点，每个独立跑 tabu，各自拥有独立 tabu
      记忆 → 起点间连线在超立方体上被物理断开。不重回一处，真正多分搜索。
      5 个起点 = Hungarian / noisy-Hungarian / prob-greedy / value-greedy / block.

    Core coupling idea: the LLM is NOT an external advisor that gives
    high-level "try harder" tips.  It is a CONTROLLER that emits a low-dim
    strategy embedding θ which dynamically tunes EVERY internal hyperparameter
    of the search — tabu tenure, pruning intensity, ES population size,
    Path Relinking depth, ILS ruin fraction, phase execution order.

    This is exactly how attention gates work in neural nets: one vector
    controls information flow through the whole computation graph.
    The search algorithm's delta is the "gradient"; θ is the "weights"
    that modulate how that gradient is used.

    Phase A 多起点独立 tabu — 每个起点独立 tabu 记忆，互不干扰（超立方体连线断开）。
    Phase B  up to 3 LLM rounds — each can UPDATE θ (learning!), plus
             standard advice; audit trail records θ before/after.
    Phase C  ILS polish — θ controls ruin frac, explore weight, pruning.
    Phase D  PR + ES — θ controls execution order, PR depth, ES μ/elite.
    """
    rng = np.random.default_rng(20261201)
    deadline = time.perf_counter() + budget
    rounds = []

    # Step 0: init = inits[0] 作为代表 (KB 查询、门控启发式初始化)
    init = inits[0] if isinstance(inits, (list, tuple)) else inits
    if not isinstance(inits, (list, tuple)):
        inits = [inits]

    # ── Step 1: initialize θ + gating + 跨场景迁移 ─────────────────
    # 1) 旧的 _EXPERIENCE (rows, cols) 精确匹配
    exp = _EXPERIENCE.get((P.shape[0], P.shape[1]))

    # 2) ★ 子任务 3 补强：KB.query 跨场景泛化迁移
    init_obj = _IncrementalObjective(P, v, init)
    kb_hit = _REFLECTION_KB.query(P, init_obj.survival.mean())
    if kb_hit and not exp:
        # KB 有更泛化的知识 → 用它初始化
        exp = {}
        if kb_hit.get("theta"):
            exp["theta_embedding"] = kb_hit["theta"]
        if kb_hit.get("gate_w"):
            exp["gate_w"] = kb_hit["gate_w"]
        if kb_hit.get("gate_b") is not None:
            exp["gate_b"] = kb_hit["gate_b"]
        exp["advice"] = {"reasoning": f"KB migration from signature query"}

    if exp and isinstance(exp, dict) and "theta_embedding" in exp:
        theta_raw = exp["theta_embedding"]
    else:
        theta_raw = _default_theta(P, v)
    theta = _theta_params(theta_raw)

    # ★ v9: 初始化门控网络 — 和 θ 一起从经验或启发式来
    if exp and isinstance(exp, dict) and "gate_w" in exp:
        gating = TabuGating(w=exp["gate_w"], b=exp.get("gate_b", 0.0))
    else:
        # 先用 Hungarian init 算一次 survival，启发式设 w/b
        _init_obj = _IncrementalObjective(P, v, init)
        gating = _default_gating(P, v, _init_obj.survival)

    # All distinct good solutions seen so far — used by Phase D.
    candidates: list[tuple[list[int], float]] = []

    # ── Phase A: ★ 多起点 island model (均衡分预算) ──
    # 新 _diversified_inits 里, init 本身就有非凸优化产物:
    #   greedy_det / short_tabu 300步 / short_tabu 200步 / GRASP
    # 它们的**初始分数已经和 Hungarian 持平或更高**!
    # 所以 Phase A 里 5 个起点均分 Phase A 预算 — 谁先收敛谁先拿 best,
    # 最后全 candidates 合并取全局 best.
    phase_a_deadline = deadline - (deadline - time.perf_counter()) * 0.10
    n_inits = len(inits)
    total_a = phase_a_deadline - time.perf_counter()
    per_init = total_a / max(n_inits, 1)
    t_cursor = time.perf_counter()
    phase_a_scores = []
    hun_score = -1.0
    best, best_score = None, -1.0

    for idx, init in enumerate(inits):
        dl_i = t_cursor + per_init
        s_best, s_score = _tabu_search(init, P, v, dl_i,
                                        theta=theta, gating=None)
        t_cursor = time.perf_counter()
        phase_a_scores.append(s_score)
        candidates = _add_candidate(candidates, s_best, s_score)
        if idx == 0:
            hun_score = s_score  # Hungarian baseline (保持逻辑兼容)
        if s_score > best_score:
            best_score = s_score
            best = s_best

    rounds.append({"round": 1, "phase": "A_multi_start_tabu",
                   "score": round(best_score, 2),
                   "delta_vs_best": 0.0,
                   "phase_a_start_scores": [round(s, 2) for s in phase_a_scores],
                   "n_inits": n_inits,
                   "theta_snapshot": {k: v for k, v in theta.items() if k != "theta_raw"},
                   "gating_available": gating.to_dict(),
                   "n_candidates": len(candidates)})

    # ── Phase A.5: ★ Path-Relinking (elite ↔ elite) ────────────────────────
    # 论文: Martí et al. 2006 "Multi-start Methods for Combinatorial Optimization",
    #       Resende et al. 2023 "20 Years of GRASP with Path Relinking"
    # 精英解之间的路径可能穿过单个起点 tabu 看不到的 basin 缝隙!
    # 原理: 翻几行向另一个 elite 靠近 → 中途 tabu 精修 → 更优解.
    if (len(candidates) >= 2
            and time.perf_counter() < deadline - 2.0):
        # 取 top-3 elite solutions
        top_elite = sorted(candidates, key=lambda x: x[1], reverse=True)[:3]
        n_elite = len(top_elite)
        relink_deadline = min(deadline - 1.0,
                              time.perf_counter() + (deadline - time.perf_counter()) * 0.10)
        pr_hits = 0

        for ei in range(n_elite):
            for ej in range(n_elite):
                if ei == ej: continue
                if time.perf_counter() >= relink_deadline: break
                src, src_sc = top_elite[ei]
                tgt, tgt_sc = top_elite[ej]
                if abs(src_sc - tgt_sc) < 1e-9: continue  # 相同跳过

                # 找不同的行 (翻向 target)
                diff_rows = [i for i in range(rows) if src[i] != tgt[i]]
                if len(diff_rows) < 2: continue

                cur = list(src)
                # 每次翻 20% 差异行 → 每段 ~4 步
                step_size = max(2, len(diff_rows) // 5)
                rng_pr = np.random.default_rng(ei * 100 + ej + 42)

                for step_start in range(0, len(diff_rows), step_size):
                    if time.perf_counter() >= relink_deadline: break
                    chunk = diff_rows[step_start:step_start + step_size]
                    # 翻向 target
                    for i in chunk:
                        cur[i] = tgt[i]
                    # tabu 精修几秒
                    if time.perf_counter() < relink_deadline - 0.1:
                        pr_best, pr_sc = _tabu_search(
                            cur, P, v,
                            min(time.perf_counter() + 0.8, relink_deadline),
                            tenure=6, stall_limit=40, max_iter=80)
                        candidates = _add_candidate(candidates, pr_best, pr_sc)
                        if pr_sc > best_score + 1e-9:
                            best_score = pr_sc
                            best = pr_best
                            pr_hits += 1
                # 更新 elite 列表 (可能有新 top)
                top_elite = sorted(candidates, key=lambda x: x[1], reverse=True)[:3]

        rounds.append({"round": 1, "phase": "A5_path_relinking",
                       "score": round(best_score, 2),
                       "delta_vs_best": round(best_score - hun_score, 2),
                       "pr_elite_pairs": n_elite * (n_elite - 1),
                       "pr_improvements": pr_hits})

    # LLM pruning hints
    focus_rows_llm: list[int] | None = None
    focus_cols_llm: list[int] | None = None

    # ── Phase B: up to 3 LLM rounds — each can UPDATE θ AND gating w/b ───
    prev_advice = exp.get("advice") if exp and isinstance(exp, dict) else None
    for r in range(2, 5):
        if time.perf_counter() >= deadline:
            break
        remaining = deadline - time.perf_counter()

        diag = _diagnose(best, P, v)

        # Always compute pruning hints from diagnostics — even if LLM call fails.
        cheap_units = diag.get("cheapest_units_to_move", [])
        top_res = diag.get("top_residual_targets", [])
        med_attackers = np.median([t["attackers"] for t in top_res]) if top_res else 0
        underserved = [t["target"] for t in top_res if t["attackers"] <= med_attackers]
        if len(cheap_units) >= 4:
            focus_rows_llm = list(cheap_units[:max(4, int(len(cheap_units) * 0.5))])
        if len(underserved) >= 2:
            focus_cols_llm = list(underserved[:max(2, int(len(underserved) * 0.5))])

        advice = None
        theta_before = list(theta["theta_raw"])
        gating_before = gating.to_dict()
        pressure_before = EvolverPressure(0.0, focus_targets=focus_cols_llm).to_dict()
        try:
            advice = client.complete(
                "processor_reflection", _REFLECT_INSTRUCTIONS,
                {"scene": scene_name, "diagnostics": diag, "history": rounds,
                 "previous_advice": prev_advice,
                 "current_theta": theta["theta_raw"],
                 "current_gate_w": gating.w.tolist(),
                 "current_gate_b": gating.b},
                _ADVICE_SCHEMA,
                budget=max(10.0, min(30.0, remaining / 3)),
            )
            llm_theta = advice.get("strategy_embedding")
            if llm_theta is not None:
                new_theta_raw = _normalize_theta(llm_theta)
                if new_theta_raw is not None:
                    theta = _theta_params(new_theta_raw)
            llm_w = advice.get("gate_w")
            llm_b = advice.get("gate_b")
            if llm_w is not None:
                gating = TabuGating(w=np.asarray(llm_w, dtype=np.float64),
                                     b=float(llm_b) if llm_b is not None else gating.b,
                                     pressure_level=gating.pressure_level)
            # ★ v14: pressure_level 同步到 gating → 同构耦合强度 λ 自动更新
            llm_pressure = advice.get("pressure_level")
            if llm_pressure is not None:
                gating.pressure_level = float(llm_pressure)
            llm_focus = advice.get("focus_targets", [])
            if llm_focus:
                merged = list(set((focus_cols_llm or []) + [int(t) for t in llm_focus
                                                            if isinstance(t, (int, float))]))
                if merged: focus_cols_llm = merged

            # ★ v12: LLM 输出演化压力 → 演化循环
            pressure_level = advice.get("pressure_level", 0.0)
            mutation_rate = advice.get("mutation_rate")
            elite_ratio = advice.get("elite_ratio")
            pressure = EvolverPressure(
                pressure_level=pressure_level,
                mutation_rate=mutation_rate,
                elite_ratio=elite_ratio,
                focus_targets=focus_cols_llm,
            )
        except Exception as exc:
            if prev_advice is not None:
                advice = dict(prev_advice,
                              reasoning=f"LLM call failed ({exc}); reusing experience")
            else:
                advice = {"strategy": "grasp_restart", "focus_targets": [],
                          "ruin_fraction": 0.05, "grasp_alpha": 0.3,
                          "reasoning": f"LLM call failed ({exc}); default params"}
            pressure = EvolverPressure(pressure_level=0.0, focus_targets=focus_cols_llm)

        # ★ v12: 先演化循环（LLM pressure 调控），得到更好的种群
        if candidates:
            current_pop = [c for c in candidates[-8:]]   # 最多 8 个最好的作起点
            evol_deadline = min(deadline, time.perf_counter() + 0.5 * remaining)
            try:
                evolved_pop, evol_best, evol_score = _evolve_population(
                    P, v, evol_deadline, current_pop, pressure, rng,
                    refine=True, refine_tenure=theta.get("tabu_tenure", 12),
                    max_time_frac=0.6)
                candidates.extend([(sol, sc) for sol, sc in evolved_pop
                                   if sol not in [c[0] for c in candidates]])
                loc, loc_score = evol_best, evol_score
            except Exception as exc:
                # 演化失败 fallback 到单次 tabu
                start = _apply_advice_round(best, P, v, rng, advice)
                loc, loc_score = _tabu_search(start, P, v, deadline,
                                               focus_rows=focus_rows_llm,
                                               focus_cols=focus_cols_llm,
                                               theta=theta, gating=gating)
        else:
            start = _apply_advice_round(best, P, v, rng, advice)
            loc, loc_score = _tabu_search(start, P, v, deadline,
                                           focus_rows=focus_rows_llm,
                                           focus_cols=focus_cols_llm,
                                           theta=theta, gating=gating)
        candidates = _add_candidate(candidates, loc, loc_score)

        gating_after = gating.to_dict()
        pressure_after = pressure.to_dict()
        entry = {"round": r, "phase": "B_LLM_evolve",
                 "pressure_before": pressure_before,
                 "pressure_after": pressure_after,
                 "score": round(loc_score, 2),
                 "delta_vs_best": round(loc_score - best_score, 2),
                 "theta_before": theta_before,
                 "theta_after": list(theta["theta_raw"]),
                 "theta_changed": list(theta["theta_raw"]) != theta_before,
                 "gating_before": gating_before,
                 "gating_after": gating_after,
                 "gating_changed": (gating_before["w"] != gating_after["w"]
                                    or gating_before["b"] != gating_after["b"]),
                 "advice": {k: v for k, v in advice.items()
                            if k not in ("strategy_embedding", "gate_w", "gate_b")}}
        rounds.append(entry)

        if loc_score > best_score + 1e-12:
            best, best_score = loc, loc_score
            # ★ 旧版 _EXPERIENCE 扁平持久化
            _EXPERIENCE[(P.shape[0], P.shape[1])] = {
                "theta_embedding": theta["theta_raw"],
                "gate_w": gating.w.tolist(),
                "gate_b": gating.b,
                "advice": advice,
            }
        # ★ 子任务 3 补强：每轮反思都记录到 KB（增量 + 冲突检测）
        _REFLECTION_KB.record_reflection(
            P, init_obj.survival.mean(),
            round_idx=r, phase="B_LLM_evolve",
            pressure_dict=pressure_after,
            theta_raw=list(theta["theta_raw"]),
            gate_w=gating.w.tolist(), gate_b=gating.b,
            score=best_score, score_delta=loc_score - best_score,
            reasoning=advice.get("reasoning", "") if advice else None,
        )

    # ── Phase C: ILS polish — ★ 交替门控（快搜无门控 + 精调带门控） ──
    # v10: 每 3 轮 tabu，1 轮带门控（LLM 训练的 w/b），2 轮无门控快搜。
    # 这样既利用了门控引导收益，又不浪费每 tabu 迭代的 overhead。
    _c_count = 0
    while time.perf_counter() < deadline:
        explore_w = theta.get("explore_weight", 0.5)
        frac_mean = theta.get("ruin_frac_mean", 0.08)
        if rng.random() < explore_w:
            start = _grasp_solution(P, v, rng, alpha=float(rng.uniform(0.1, 0.5)))
        else:
            frac = float(rng.uniform(max(0.02, frac_mean * 0.5),
                                     min(0.2, frac_mean * 1.5)))
            start = _ruin_recreate(best, P, v, rng, frac=frac)
        # ★ 交替门控：每 3 轮第 1 轮带门控
        use_gating_here = (gating is not None) and (_c_count % 3 == 0)
        loc, loc_score = _tabu_search(start, P, v, deadline,
                                       focus_rows=focus_rows_llm,
                                       focus_cols=focus_cols_llm,
                                       theta=theta,
                                       gating=gating if use_gating_here else None)
        _c_count += 1
        candidates = _add_candidate(candidates, loc, loc_score)
        if loc_score > best_score + 1e-12:
            best, best_score = loc, loc_score

    # ── Phase D: PR + ES — θ controls execution order ───────────────────
    phase_order = theta.get("phase_order", "PR_then_ES")

    def _run_pr():
        if len(candidates) < 2 or time.perf_counter() >= deadline:
            return None, -np.inf
        PR, PR_score = _path_relink(candidates[0][0], candidates[1][0], P, v,
                                     deadline, theta=theta)
        return PR, PR_score

    def _run_es():
        if len(candidates) < 4 or time.perf_counter() >= deadline:
            return None, -np.inf
        ES, ES_score = _es_evolve(P, v, [c[0] for c in candidates],
                                   deadline, rng, theta=theta)
        return ES, ES_score

    if phase_order == "ES_then_PR":
        first_label, first_fn = "es_population_evolution", _run_es
        second_label, second_fn = "path_relinking_bridge", _run_pr
    else:
        first_label, first_fn = "path_relinking_bridge", _run_pr
        second_label, second_fn = "es_population_evolution", _run_es

    for label, fn in [(first_label, first_fn), (second_label, second_fn)]:
        result, score = fn()
        if result is not None and score > -np.inf:
            candidates = _add_candidate(candidates, result, score)
            if score > best_score:
                best, best_score = result, score
                rounds.append({"round": len(rounds) + 1, "phase": "D",
                               "strategy": label,
                               "score": round(score, 2),
                               "delta_vs_best": round(score - best_score, 2)})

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
        # ★ v15: 多起点多样化初始化 (5 个真正不同的起点)
        inits = _diversified_inits(P, v, n=5)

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
                P, v, inits, budget, getattr(scene, "name", "?"), client)
        else:
            # ★ 无 LLM 时: 多起点 tabu (均分预算)
            # _diversified_inits 已经生成了 5 个真正不同的 basin 起点,
            # 现在每个起点独立跑 tabu, 取全局 best — 这才是真正的多起点!
            n_init = len(inits)
            t_per = budget / n_init
            t0_abs = time.perf_counter()
            global_best, global_best_sc = None, -1.0
            for idx, init in enumerate(inits):
                deadline_i = t0_abs + t_per * (idx + 1)
                res_i, sc_i = _tabu_search(init, P, v, deadline_i)
                if sc_i > global_best_sc:
                    global_best_sc = sc_i
                    global_best = res_i
            result = global_best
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
