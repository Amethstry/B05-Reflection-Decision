# B05 官网提交包工作区

队伍：**知行智策队**（编号 T001624）  
版本：`v1.2`（速度版，最终提交候选）  
官方更新：[附件5 评分/数据说明](../integration/OFFICIAL_UPDATE_20261202.md)

## 当前状态

已提交版本、本地验收包和可用于方案及答辩的运行证据见 [通用框架与验收证据](ENGINEERING_ACCEPTANCE_20261202.md)。

**代码包：v1.2 已就绪（速度版）**

- `tmp/integration_processor_20261202_1027/submission_final_v12/知行智策队_代码_v1.2.zip`
- SHA-256：`c5cc9366d4aaaf047873c45fe745a912d9f213374bb1ee5cafd91901c7bfcbd8`
- `check_code`：0 个问题
- v1.1 保留回滚：`submission_final_v11/知行智策队_代码_v1.1.zip`，SHA-256 `13207ced...`

**技术方案：v1.2 最终版已生成**

- `tmp/integration_processor_20261202_1027/submission_final_v12_docs/知行智策队_方案.zip`
- SHA-256：`89b35ce97bf9b9b88081986be2fcdfcd598b424efbb95044cae72e9543c87852`
- `check_materials`：通过
- 内含：2 份团队场景 JSON、场景描述 PDF、解决方案 PDF、答辩 PPTX

注意：附件5 明确 8 个变化用例仅作参考，最终重点为 20×50 / 200×500 两个基线用例；10 场景全量数据用于鲁棒性验收。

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
