# 处理器算法集成与测试记录（2026-12-02）

## 1. 集成范围

- 来源分支：`Amethstry/B05-Reflection-Decision:task/ug1-processor-support`
- 来源提交：`f355095030604109bda58e513267e7da1f04d7d7`（processor v19，比已合并的 PR #2 多 30 个提交）
- 集成基线：`scscsc11/B05-Reflection-Decision:main`，提交 `244d9bc81d867952d6ff9080ed600d71fd84e17b`
- 集成分支：`task/gradA-processor-integration-20261202`
- 合并方式：`git merge --no-ff`，保留处理器算法的开发历史；A 侧原分支 `task/gradA-reflection-integration` 未改动。

新增或变更的交付文件：

| 文件 | 说明 |
| --- | --- |
| `dev/src/processor.py` | 处理器算法 v19，`process(scene, mode) -> list[int]` |
| `dev/tests/processor_test_fixtures.py` | 官方自测场景加载夹具 |
| `dev/tests/test_processor_runtime.py` | 运行支撑模块单元测试 |
| `dev/tests/test_processor_contract.py` | 输入、模式与输出契约测试 |
| `dev/requirements.txt` | 新增 `numpy==1.26.4`、`scipy==1.13.1` |
| `docs/processor/PROCESSOR_SUPPORT_REPORT.md` | 采用邓咏慷 v0.2 交付版本 |

## 2. 集成适配

1. **依赖**：`processor.py` 使用 NumPy 和 SciPy 的 `linear_sum_assignment`。本地测试虚拟环境和 Docker 镜像均已安装 `numpy==1.26.4`、`scipy==1.13.1`；Docker 基础镜像为 `python:3.11-slim`。
2. **测试夹具路径**：原文件写死 `B05-Reflection-Decision/dev/src` 和 `extracted/selftest`，已改为仓库内的 `dev/src` 和 `data/selftest`。
3. **契约测试路径**：同步移除 `B05-Reflection-Decision` 前缀，统一以仓库根目录解析。

## 3. 集成测试发现并修复的问题

### 3.1 LLM 反思阶段被 Phase A 饿死

`_reflect_loop` 原先把整个 `deadline` 交给 Phase A 的 tabu 搜索；实测 8 秒预算下 Phase A 用满全部时间，`_FakeAdvisor.complete` 调用次数为 0，`rounds` 只有 Phase A。也就是说，`rethink` 在默认配置下没有真正进入 LLM 反思阶段。

修复：Phase A 默认只使用 60% 预算，预留 40% 给 Phase B/C/D；可用 `PROCESSOR_REFLECTION_RESERVE_FRACTION` 覆盖，设为 `0` 可恢复旧行为。修复后 8 秒预算的单场景实测出现 3 次 advisor 调用、4 个 A/B 反思轮次。

### 3.2 反思审计日志被重复的 `phase` 参数打断

`processor.py` 调用 `ctx.log.info("reflection_round", phase="reflection", **entry)`，而 `entry` 本身带有 `phase`，触发 `TypeError`；外层宽泛异常捕获吞掉了错误，导致没有 `reflection_round` 日志，`process_done` 也缺失。已改为由 `entry["phase"]` 提供阶段字段。

### 3.3 最终返回解与记录的分数不一致

实测 `_reflect_loop` 返回的 `best_score` 可能来自另一候选，返回的 `best` 实际目标值更低。已在函数末尾按 `candidates` 中每个解的实际目标值重新选优，并追加 `final_selection` 审计轮次。轮次日志中的历史 `score` 仍可能高于最终实际分数，最终选择以重算值为准。

## 4. 测试结果

### 4.1 回归与模块测试

| 测试 | 结果 |
| --- | --- |
| A 侧调度、知识、反思、团队集成 | 27/27 通过 |
| A 侧输入输出 | 7/7 通过 |
| 处理器运行支撑测试 | 17/17 通过 |
| 处理器契约测试 | 15/15 通过 |
| 合计 | 66 项通过 |

说明：邓咏慷交付报告写的是“runtime 24 + contract 17”，实际 `unittest` 收集为 17 + 15 = 32；本记录按实际收集数。

### 4.2 主机全量场景

命令要点：

```bash
cd dev
DATA_ROOT=../tmp/integration_processor_20261202_1027/full_input \
PROCESSOR_FAKE_LLM=1 PROCESSOR_LLM_REFLECTION=0 PROCESSOR_RETHINK_BUDGET_S=8 \
python -B src/main.py --task all --test --out-dir ../tmp/integration_processor_20261202_1027/full_llm_output
```

- 10 个官方自测场景 × 2 种模式 = 20 份结果。
- 全部通过 `scene_io.check_result`、索引范围检查和目标函数复算。
- 总耗时约 80.6 秒；`rethink` 在 10 个场景上均高于 `norethink`。
- 证据目录：`tmp/integration_processor_20261202_1027/full_llm_output/`。

以下分数为“蓝方预期被毁伤价值”，仅用于同一实现内的模式对比；使用 `PROCESSOR_FAKE_LLM=1` 的静态 advisor，**不是真实模型效果，也不是官方评分**。

| 场景 | norethink | rethink | 差值 |
| --- | ---: | ---: | ---: |
| scene1_0_50_20 | 763.708918 | 944.302003 | 180.593084 |
| scene1_1_40_30 | 1087.255013 | 1159.666759 | 72.411747 |
| scene1_2_50_20 | 754.110581 | 942.285102 | 188.174521 |
| scene1_3_50_20 | 991.772794 | 1137.213591 | 145.440798 |
| scene1_4_50_20 | 481.072034 | 661.298670 | 180.226636 |
| scene2_0_500_200 | 7755.672486 | 9654.475436 | 1898.802950 |
| scene2_1_400_300 | 11236.880054 | 11931.474733 | 694.594679 |
| scene2_2_500_200 | 7681.961793 | 9664.340088 | 1982.378296 |
| scene2_3_500_200 | 9699.957268 | 11379.137445 | 1679.180177 |
| scene2_4_500_200 | 4827.096700 | 6778.284377 | 1951.187677 |

### 4.3 Docker

- 镜像：`b05-integration-20261202-v2`
- 镜像 ID：`sha256:cd65832ee146122f21618a8ea1940081ba66b0e1fab280adc327b95184731402`
- 运行参数：`--network none`、只读输入挂载、`PROCESSOR_FAKE_LLM=1`、`PROCESSOR_RETHINK_BUDGET_S=8`
- 2 个场景 × 2 种模式 = 4 份结果，全部合法。
- 容器日志中 `reflection_round` 14 条，4 个场景/模式均写出 `process_done`。
- 证据目录：`tmp/integration_processor_20261202_1027/docker_llm_output/`、`docker_llm.log`。

### 4.4 官方结构检查

`dev/tests/check_submission.py --inputs ... --outputs ...`：

- 主机 20 份结果：`结果格式检查通过 20 个文件`。
- 容器 4 份结果：`结果格式检查通过 4 个文件`。
- 脚本最终退出码为 `1`，原因是代码包、方案包、初赛成果简介尚未提供；结果格式本身已通过。

## 5. 证据与边界

- 处理器批量与容器测试使用进程内 `_FakeAdvisor` 或 `PROCESSOR_LLM_REFLECTION=0`，`--network none` 运行容器；这些结果不代表真实模型。
- 真实模型已在第 6 节完成 2 个场景的有界联调；官方正式评分仍未进行，后续新增付费调用仍需队长授权。
- `rethink` 的搜索受墙钟预算影响，大场景在主机与容器之间可能出现小幅结果差异；同一容器内的两次运行也可能不同。`norethink` 为确定性输出。
- 处理器交付报告中的测试数量与实际收集数不一致，已在上文记录。

## 6. 真实模型联调

2026-12-02 已用 `qwen3.8-27b` 完成全量 10 个官方自测场景 × 3 轮反思的 Docker 真实运行：30/30 次调用成功，20/20 份输出通过结构检查。早期 2 场景联调、失败重试和边界见 [Qwen 真实模型联调记录](QWEN_REAL_RUN_20261202.md)；全量指标见 [B05 全量真实模型验收记录](FULL_ACCEPTANCE_20261202.md)。
