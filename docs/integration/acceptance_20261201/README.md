# B05 集成验收交接（2026-12-01）

验收基线为 `main` 提交 `8f8931d`，覆盖研究生 A 的集成回归、合成输入的容器接口和民用工单的本地 HTTP 流程。 [候选提交](https://github.com/scscsc11/B05-Reflection-Decision/commit/8f8931d6170a10e5616d3331795c5fc9679a038d)

## 验收结果

- WSL 中通过 34 项回归，其中 27 项覆盖调度、反思、知识和离线评分，7 项覆盖输入输出。两份合成输入通过宿主入口检查，校验模式输出为空，固定夹具的两种模式各写出 2 份同名结果。 [集成验收清单](../INTEGRATION_CHECKLIST.md)
- Docker 构建、输入校验、固定夹具及结构检查均退出 `0`。容器网络关闭，输入只读挂载，4 份结果通过结构检查。镜像 ID 为 `sha256:f06ac84e8ea87d67765dbb4e506808e49dfc4816a75a1d37b3475608d3dd213d`。 [Docker 交付](https://github.com/scscsc11/B05-Reflection-Decision/pull/4)
- 冻结民用工单以 8 条种子、24 条留出运行。种子、初判、无历史复核、有历史复核和条件复核阶段的本地 HTTP 请求分别为 16、24、24、24 和 0。离线评分与请求审计均通过，88 次请求全部来自本地脚本网关，外部模型调用为 0。本次条件复核均跳过。

## 运行支撑复验

从仓库根目录运行以下探针。探针使用临时目录和虚构配置，可在模块更新后复跑。

```bash
python3 -B docs/integration/acceptance_20261201/probe_processor_runtime.py
```

`8f8931d` 的正常路径通过计时、预算、配置优先级、JSON 行日志和上下文收尾检查。模块负责人可按以下三项边界复验。 [运行支撑交付](https://github.com/scscsc11/B05-Reflection-Decision/pull/2)

1. 创建或调整预算时拒绝 `NaN` 和 `Infinity`，初始化日志可由严格 JSON 解析器读取。
2. 附加字段不能改写固定日志字段，例如 `scene_id`。
3. 初始化日志只记录获准字段，任意配置键的值不能进入日志。

基线会复现上述问题，探针以非零退出码报告。修复后以全部检查通过作为复验标准。

## 民用工单复跑

从仓库根目录运行。脚本在本机启动测试网关，沿用冻结清单生成的阶段命令，并为结果标记 `simulated_gateway`。输出包含离线评分、逐阶段调用审计和网关记录。

```bash
python3 -B docs/integration/acceptance_20261201/run_civilian_http.py
```

## 场景与证据汇总

冻结清单中的 11 个摘要均与 WSL 工作文件、候选工作文件及 Git blob 一致。将冻结文件的 LF 在内存中换成 CRLF 后，逐项得到队友报告中的差异值。证据汇总沿用原清单摘要，报告差异时注明核验所用的换行格式。 [场景核对报告](https://github.com/scscsc11/B05-Reflection-Decision/blob/70c5eb6cc5e3106fbd5500a726d4f5aeeba05f5c/docs/scenario/SCENARIO_PACKAGE_CHECK.md#L127)

以下历史用量来自 4 份已核对摘要的民用记录。每条汇总保留 `evidence_type`、`request_count` 和 `observed_tokens`，并按表映射原始字段。

| 案例 | 证据类型 | 请求次数 | Token | 请求次数字段 | Token 字段 |
| --- | --- | ---: | ---: | --- | --- |
| `req-h01` | `real_model` | 2 | 928 | `requests` | `observed_total_tokens` |
| `req-h02`、`req-h03` | `real_model` | 2 | 586 | `requests` | `observed_tokens` |
| `req-s01` | `real_model` | 2 | 901 | `requests` | `observed_tokens` |
| `req-h02`、`req-h03` | `offline_audit` | 0 | 0 | `model_requests` | `observed_tokens` |

前三条合计 6 次历史请求、2,415 Token。最后一条是对保存的初判和种子库做的只读审计，零值按实际记录保留。
