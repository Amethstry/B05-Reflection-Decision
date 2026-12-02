# B05 官网提交包工作区

队伍：**知行智策队**（编号 T001624）  
版本：`v1.1`（按官方问答修正）  
官方更新：[附件5 评分/数据说明](../integration/OFFICIAL_UPDATE_20261202.md)

## 当前状态

已提交版本、本地验收包和可用于方案及答辩的运行证据见 [通用框架与验收证据](ENGINEERING_ACCEPTANCE_20261202.md)。

**代码包：v1.1 已就绪（按官方问答修正）**

- `tmp/integration_processor_20261202_1027/submission_final_v11/知行智策队_代码_v1.1.zip`
- SHA-256：`13207ced40a8ff23d0403a6b4b08e73c3a69d3589fb27f802e9c69e7540b6cbe`
- `check_code`：0 个问题

**文字/演示初稿：已生成**

- `tmp/integration_processor_20261202_1027/submission_docs/B05_成果简介_V1.0_DRAFT.docx/.pdf`
- `tmp/integration_processor_20261202_1027/submission_docs/B05_反思式决策解决方案_V0.1_DRAFT.docx/.pdf`
- `tmp/integration_processor_20261202_1027/submission_docs/B05_答辩汇报片_V0.1_DRAFT.pptx/.pdf`
- `tmp/integration_processor_20261202_1027/submission_docs/B05_红蓝对抗场景描述_V0.1_OUTLINE.docx/.pdf`

这些文件已填入队名，但仍带“草案”标记，不能直接作为最终提交件。

**方案包：第一版已生成（内容仍是草案）**

- `tmp/integration_processor_20261202_1027/submission_final/知行智策队_方案.zip`
- SHA-256：`E967CEF0390A2445CAB3D3C4C163F7D0B77117AC1174683D93AEBED8E428A69D`
- `check_materials`：通过
- 内含：2 份团队场景 JSON、场景描述 PDF、解决方案 PDF、答辩 PPTX

注意：附件5 明确 8 个变化用例仅作参考，最终重点为 20×50 / 200×500 两个基线用例；10 场景全量数据用于鲁棒性验收。

第一版方案包已经能通过结构检查，但解决方案 PDF/PPTX 仍是草案；冲专家分前应替换为最终稿。

## 构建命令

材料按官方结构放好后运行：

```bash
python3 docs/submission/build_submission.py \
  --team-name "正式队名" \
  --version "v1.0" \
  --materials-dir /path/to/materials \
  --intro /path/to/成果简介.docx \
  --out-dir submission
```

`materials` 目录结构：

```text
materials/
└── <队名>_方案/
    ├── <队名>_Scene/
    │   └── *.json
    ├── <队名>_红蓝对抗场景描述.pdf
    ├── <队名>_反思式决策解决方案.pdf
    └── <队名>_答辩汇报片.pptx
```

脚本会生成：

- `<队名>_代码_<版本号>.zip`
- `<队名>_方案.zip`

并调用 `dev/tests/check_submission.py` 检查代码包和方案包；有缺项会返回非零并打印原因。

## 提交前红线

- 代码包不能包含 `tests/`、`tmp/`、`.env`、`.env.local`、自测数据。
- 模型地址、模型名、密钥只能运行时注入，不写入镜像或代码。
- 方案包中的 PDF/场景 JSON 必须与最终报告版本一致。
- 官网提交由队长确认；提交前记录候选提交号、包 SHA-256 和检查输出。
