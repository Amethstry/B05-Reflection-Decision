# B05 反思式决策 — 方案设计报告 (v50)

> 参赛作品: 火力分配反思式决策系统 (dev/src)
> 分支: `task/v42b-processor-speedup` → PR #13 → 队长仓库 `scscsc11/B05-Reflection-Decision`
> 报告版本: 2026-12-08, 对应 commit 8749ccaa

---

## 1. 算法总架构

### 1.1 双模式输出 (官方 p1 / p2)

| 模式 | 算法 | 单 scene 耗时 | 角色 |
|---|---|---|---|
| **norethink (p1)** | Hungarian + Marginal Greedy | ~40ms | 初始解 (v27 实测毁伤 85.6%) |
| **rethink (p2)** | LLM 门控禁忌搜索 + 解级 warm-start + LNS | ~145ms | **p1 的反思进化版** (官方 Q&A 问题1 合规) |

**反思进化链 (问题1 要求)**: p2 以 p1 同源的 Hungarian 起点为基, 由 LLM 输出的门控参数
(gate_w[4]/gate_b/pressure/tabu_tenure/alpha) 重塑禁忌搜索的每一步邻域选择,
最终解与 p1 的差异可全部追溯到 LLM 反思输出 — audit log (`llm_audit` 事件) 逐 scene 记录
LLM 完整 reasoning + 实际生效的门控参数 + warm-start 决策, 评审可逐条核对。

### 1.2 LLM 参与链路 (纪律1: 有调用、有输出、不截断、看得见、真改变)

```
★ v51 纪律 (2026-12-08 拍板): LLM 全程只调 1 次 — batch 单请求接收全部 20 scene 诊断,
输出 20 组门控参数 (每 scene 专属一组); 后续 scene 直接复用, 不再逐 scene 调用.
门控来源递进 (batch miss 时走兜底链, 均为非 LLM 调用, 审计可查):
  ① batch hit    — batch 响应中本 scene 的专属参数 (~0ms, 主链)
  ② 相似缓存 hit — 同 shape 内 cosine≥0.85 的历史 LLM 门控 (GPTCache 式, <1ms)
  ③ unroll 网络  — 后台从已跑 scene 蒸馏的读出矩阵 (~1µs)
  ④ 启发式默认   — 最终兜底
batch 调用失败自动重试 1 次 (全程最多 2 个 request); 两次都失败 → 全程走兜底链,
审计标记 [v50 batch miss/timeout → cache/unroll/heuristic (v51 discipline)].
```

**防截断三重保障**:
- LLM_MAX_OUTPUT_TOKENS 默认 512 (单 scene 输出充分); batch 模式经 `max_tokens_override=4000` 显式放大
- budget 为 HTTP 整体超时 (per-scene 3s / batch 30s): 要么完整 JSON 返回, 要么整体失败 — 不存在半截输出
- reasoning 全程不截断落盘 (v48 修复: `llm_audit` 事件写入 audit log)

**纪律2 (严格顺序)**: `main.py` 逐 scene 串行 — scene N 的 norethink+rethink 完成并立即原子写出文件后,
才进入 scene N+1。executor 的 LLM 预取仅是后台参数获取, 不改变处理顺序。

### 1.3 禁忌搜索 × 门控网络耦合

LLM 输出的 gate_w[4]/gate_b 作用于每一步邻域评估:

```
G[i][j] = sigmoid(gate_w[0]·P[i][j] + gate_w[1]·v[j]·s[j]
                  + gate_w[2]·δ(x[i]==j) + gate_w[3]·tabu_norm[i][j] + gate_b)
```

Python GIL 保证 executor 线程热插拔共享 TabuGating 对象的原子性 — 主线程 tabu 每步读最新值。
v46 起 LLM 还直接调控 `tabu_tenure` (禁忌表长 3~50) 与 `alpha` (剪枝强度 0~1)。

---

## 2. 速度设计 (官方 Q&A 问题2: 排行榜 = 效果分 + 时间分)

### 2.1 时间模型 (10 scenes 总时长 — 官方 Q&A 问题7: 比赛输入为 10 个文件; v51 纪律: 1 次 batch 调用为主链)

| 场景 | v51 总时长 | 队长基线 (10 scene, 30s/scene rethink) |
|---|---|---|
| LLM 快 (生成 ≥200 tok/s) | **≈ T_batch + 2.2s** (~950 tok ÷ 速率 + 0.5s + 2.2s) | ≈ 300s |
| LLM p50 = 2s (≈200 tok/s) | **≈ 7.4s** (batch 输出 ~950 tok) | ≈ 300s |
| batch 失败 (重试 1 次仍败) | **≈ 2.6s** (启发式兜底, 无 LLM 等待) | ≈ 300s |

- 公式: `T_batch(~950 tok 生成) + 2.2s 硬处理 + 0.3s 写文件`; LLM 时间只出现 1 次, 不随 scene 数增长
- 硬处理构成: norethink 0.4s + rethink 10×145ms (单段 tabu 120ms) + 写文件 0.3s
- 旧 per-scene 模式 (10 次调用) 保留为兼容路径, 显式 `PROCESSOR_LLM_MODE=per-scene` 才启用

### 2.2 官方 Q&A 问题7 合规 (逐 scene 流式输出)

`main.py`: `prepare_output_dir` 预建目录 → 每 scene 两个 mode 处理完立即
`write_scene_result` 原子写出 (`mkstemp + os.replace`, evaluator 即刻可见完整文件)。
不一次性输出 10 个文件 — 时间得分按每个结果的产出时刻计。

### 2.3 超立方收缩 (解空间维度裁剪 — 数学保证)

赛题结构使收缩合法: 攻击预算固定 (rows 发全打) → 解空间是分配空间 {0..cols}^rows
而非子集选择; 毁伤增量 = P·剩余survival·v ≥ 0 单调非负 → 增益上界可预计算。
三层收缩 (`_tabu_search` 内, 一个完整策略 = 超立方一个顶点):

| 层 | 机制 | 保证 |
|---|---|---|
| Stage 1 静态 (v25.18) | 逐行上界 `v_j·P_ij < η·max_k(v_k·P_ik)` → provably 死边, η=0.01, 每行 min_cols=3 保底 escape | 严格: 正增益上界 < η·最大移除损失 → delta 恒负 |
| Stage 3 动态 | 每步 `delta>0` 实时掩码; 全负行保留全边 (escape 安全阀) | 运行时自适应 |
| G 动态边 (v11) | 邻域边存在性由 isomorphic_bias (LLM 门控) 调制 | LLM 调控超立方拓扑 |

效率账: 收缩不改总时长 (tabu 为 deadline 型), 全部兑换为搜索深度 —
典型 scene 每步候选 2500→500 (80% 裁剪), 叠加 v24.4 delta 增量缓存 (18×),
120ms 内迭代深度 ≈ 队长 30s 预算的数倍, 而单 scene 用时为其 1/250。

---

## 3. 经验复用与知识库 (官方 Q&A 问题4 合规声明)

| 机制 | 来源 | 说明 |
|---|---|---|
| `_GATING_CACHE` 相似缓存 | 比赛运行时自积累 | 同 shape scene 的 LLM 门控输出, cosine 相似检索 (GPT Semantic Cache, arXiv 2411.05276 验证路线) |
| `_SOLUTION_CACHE` 解级 warm-start | 比赛运行时自积累 | 历史最优解注入新 scene (ESTO arXiv 2601.08663 / QAP warm-start arXiv 2604.20109 机制) |
| `_REFLECTION_KB` 反思知识图谱 | 比赛运行时自积累 | scene 签名 → 反思记录/冲突检测/跨场景迁移 |
| `_SOLUTION_CACHE` 之外的 SQLite experience_store | 比赛运行时自积累 | 版本化 lesson, 无任何外部数据 |

**知识库来源声明**: 全部知识条目由本程序在比赛运行期间对 LLM 输出与搜索结果的记录自举生成,
不包含任何预训练权重、外部语料或版权数据 (问题4 合规)。

---

## 4. 官方 Q&A 八条合规对照 (2026-12-08 办公室答复)

| # | 规则 | 落实 |
|---|---|---|
| 1 | p2 须由 p1 算法反思进化 | rethink 反思链 + `llm_audit` 逐条追溯 (§1.1) |
| 2 | 排行榜含时间分 | §2 速度设计 (100×+ 提速) |
| 3 | qwen API / 极智助手 | `LLM_BASE_URL/MODEL/API_KEY` 环境变量, 兼容 OpenAI 协议 |
| 4 | 知识库须说明来源 | §3 声明 (运行时自举, 无外部数据) |
| 5 | 任务一场景规范 | 不涉及本仓库 (任务二代码) |
| 6 | 输出范围 1~N | `main.py` +1 转换 |
| 7 | 逐个处理立即输出 | `write_scene_result` 原子流式 (§2.2) |
| 8 | 榜单周五 10:00 | 流程信息 |

---

## 5. 版本演进摘要 (PR #13)

| 版本 | 内容 |
|---|---|
| v42b→v43 | LLM budget 0.01s 硬编码修复 (LLM 此前从未真实执行) |
| v44 | 双映射热插拔: executor 线程直写共享 TabuGating |
| v45 | 跨 scene LLM 门控缓存 |
| v46 | LLM 动态调控 tabu_tenure/alpha |
| v47/v48 | 相似缓存 (cosine) + 解级 warm-start + llm_audit 落盘 (P0 修复) |
| v49 | 算法展开: 后台蒸馏读出网络 (amortized optimization) |
| 规则7修复 | 逐 scene 流式输出 (对齐主干, 消除批量写退化) |
| v50 | batch LLM 模式 (慢 LLM 40s→25s) + gating 就绪单段 tabu (-0.8s) |
| **v51** | **纪律变更: LLM 全程只调 1 次 (batch 覆盖全部 scene), 后续直接复用; miss 走 cache/unroll/启发式兜底, 废除 per-scene 调用; batch 默认模式** |

## 6. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | 必填 | 评测注入 |
| `LLM_MAX_OUTPUT_TOKENS` | 512 | 单 scene 输出上限 |
| `LLM_TIMEOUT_SECONDS` | 120 | HTTP 硬超时 |
| `PROCESSOR_LLM_MODE` | per-scene | `batch` = 单次调用覆盖全部 scene |
| `PROCESSOR_BATCH_BUDGET` | 30s | batch 调用整体预算 (防截断) |
| `PROCESSOR_PREFETCH_BUDGET` / `PROCESSOR_FALLBACK_BUDGET` | 3.0s | per-scene LLM 预算 |
| `PROCESSOR_CONSUME_TIMEOUT` | 3.5s | prefetch 等待上限 |
| `PROCESSOR_FAKE_LLM=1` | — | 本地无 LLM 联调 |

## 7. 队长验证清单

```bash
python -m py_compile dev/src/processor.py dev/src/main.py dev/src/llm_client.py   # 语法
python dev/llm_probe.py                                                            # 实测 LLM p50
python dev/src/main.py --task all                                                  # 全量跑
# 检查每个 scene: audit log 含 llm_audit 事件 (完整 reasoning + gate 参数)
# p50 > 1.2s 时加测: PROCESSOR_LLM_MODE=batch PROCESSOR_BATCH_BUDGET=30 python dev/src/main.py --task all
```
