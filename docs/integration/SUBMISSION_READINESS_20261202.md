# 打包与提交状态（2026-12-02）

- 队伍：**知行智策队**（编号 T001624）
- 本地验收包为 `v1.1`，平台状态见本页结论。
- 官方口径更新：[附件5 评分/数据说明](OFFICIAL_UPDATE_20261202.md)

## 1. 已完成的算法验收

- 10 个官方自测场景 × 2 种模式 × 3 轮反思
- Docker 内真实 `qwen3.8-27b`，30/30 次调用成功，`finish_reason=stop`
- 20/20 份输出通过官方结构检查
- 总 P1 45,279.488，P2 54,259.249，Ptotal 62,046.463
- 总差值 8,979.761，P2/Ptotal 87.4494%
- 详见 [全量真实模型验收记录](FULL_ACCEPTANCE_20261202.md)

## 2. 代码包

干净目录构建、官方入口 fake 运行、mock 网关格式检查结果见 [代码包提交前验证](PACKAGE_VALIDATION_20261202.md)；官方问题 6/7 的修正见 [官方问答修正](OFFICIAL_QA_20261202.md)。

评分优化（norethink 基线 + 20 秒/2 轮提交 profile）见 [评分导向的算法优化记录](ALGORITHM_OPTIMIZATION_20261202.md)。

- 正式命名：`tmp/integration_processor_20261202_1027/submission_final_v11/知行智策队_代码_v1.2.zip`
- 大小：65,683 bytes
- SHA-256：`c5cc9366d4aaaf047873c45fe745a912d9f213374bb1ee5cafd91901c7bfcbd8`
- `check_submission.check_code`：**0 个问题**
- 根目录：`Dockerfile`、`run.sh`、`requirements.txt`、`README.md`、`.dockerignore`
- 源码：`src/` 下 8 个模块，含 `processor.py`
- 不含 `tests/`、`tmp/`、`.env`、`.env.local`

代码包已按官方格式命名。v1.2 已按官方问答改为 1-based 输出、逐场景发布，并删除基线兜底；版本号 `v1.1`。

## 3. 第一版方案包

官方附件5 说明：8 个变化用例仅参考，最终重点为 20×50 / 200×500 两个基线用例；详见 [官方更新说明](OFFICIAL_UPDATE_20261202.md)。

已补第一版团队场景：

- `data/team_scenario/team_scene_0_50_20.json`
- `data/team_scenario/team_scene_1_40_30.json`
- `data/team_scenario/manifest.json`

第一版方案包：

- 文件：`tmp/integration_processor_20261202_1027/submission_final/知行智策队_方案.zip`
- SHA-256：`89B35CE97BF9B9B88081986BE2FCDFCD598B424EFBB95044CAE72E9543C87852`
- 结构：`知行智策队_Scene/` 2 份 JSON、红蓝对抗场景描述 PDF、反思式决策解决方案 PDF、答辩 PPTX
- `check_materials`：通过
- 注意：解决方案 PDF 和答辩 PPTX 仍是草案，专家评分可能一般；第一版用于打通提交链路，冲分前应替换为最终稿。

## 4. 文字与演示初稿

以下文件位于 `tmp/integration_processor_20261202_1027/submission_docs/`，已填入队名，但仍标注“草案”：

- `B05_成果简介_V1.0_DRAFT.docx/.pdf`
- `B05_反思式决策解决方案_V0.1_DRAFT.docx/.pdf`
- `B05_答辩汇报片_V0.1_DRAFT.pptx/.pdf`
- `B05_红蓝对抗场景描述_V0.1_OUTLINE.docx/.pdf`

构建脚本与说明：

- `docs/submission/build_submission.py`
- `docs/submission/README.md`

脚本会按正式队名/版本号生成代码包和方案包，并调用官方结构检查；当前缺少方案包材料时会返回 `NOT_READY`。

## 5. 成果简介

- 旧稿：`docs/成果简介_通用软件验证稿.md`，内容仍是早期校园工单验证，未包含全量红蓝对抗结果。
- 新稿：`docs/成果简介_全量验收稿.md`，已按 10 场景 × 3 轮真实运行更新，待队长确认后定稿。
- 官方要求不超过 1500 字；新稿需要最终按平台栏目和队名调整。

## 6. 需要队长确认

1. 队伍正式名称和提交版本号（用于代码包/方案包/简介命名）。
2. 方案包三份材料：场景描述 PDF、解决方案 PDF、答辩 PPTX。
3. 团队自主场景 JSON 是否已整理；如未整理，需要先放到 `data/team_scenario/` 并核对清单。
4. 官网提交账号、提交窗口和当天提交次数。

## 7. 结论

截至 2026 年 12 月 2 日，队长在 DSH 会话中确认已向官网提交 v1.0。v1.1 已打包并完成本地结构验收，当时列为下一次提交的候选版本。现有交接材料未附官网回执或评分。
