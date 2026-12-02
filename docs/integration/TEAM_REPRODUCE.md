# 队友复现与迭代说明（邓同学）

分支：`task/gradA-processor-integration-20261202`  
代码包/评分 profile：20 秒 / 2 轮，`rethink` 不低于 `norethink` 的兜底已启用。

## 1. 拉分支

```bash
git clone -b task/gradA-processor-integration-20261202 \
  https://github.com/scscsc11/B05-Reflection-Decision.git
cd B05-Reflection-Decision
```

不要直接改 `main`；在这个分支上迭代，完成后提 PR。

## 2. 安装依赖

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r dev/requirements.txt
```

当前依赖只有：

```text
numpy==1.26.4
scipy==1.13.1
```

## 3. 准备官方自测数据（clone 后必须做）

`data/selftest/` 被 `.gitignore` 排除，clone 下来是空的。仓库是公开的，**不要把官方数据提交上去**；把通过队内渠道拿到的官方 zip 路径传给脚本：

```bash
python3 scripts/setup_selftest.py \
  --zip /path/to/赛题自测场景.zip
ls data/selftest/scene*.json | wc -l   # 应为 10
```

脚本会只解压 10 个官方场景文件，校验文件名、大小和 SHA-256；已存在时需显式加 `--force`。

官方数据由团队通过允许渠道取得；不要把它提交进公开仓库。没有这 10 个文件时，`test_processor_contract` 和全量运行会失败。详细说明见 [官方自测数据配置](../operations/SELFTEST_DATA_SETUP.md)。

## 4. 先跑 fake 模式（不花钱、不联网）

```bash
cd dev
DATA_ROOT=../data/selftest \
PROCESSOR_FAKE_LLM=1 \
PROCESSOR_RETHINK_BUDGET_S=2 \
python3 -B src/main.py --task all --test --out-dir ../tmp/team_fake
```

预期：`norethink/` 和 `rethink/` 各 10 份 JSON，退出码 0。

## 5. 跑真实模型

不要提交 `.env` 或 key。用自己的授权环境注入：

```bash
export LLM_BASE_URL="https://<gateway>/compatible-mode/v1"
export LLM_MODEL="qwen3.8-27b"
export LLM_API_KEY="<your-authorized-key>"
export LLM_ENABLE_THINKING=0
export LLM_USE_JSON_SCHEMA=0
export PROCESSOR_RETHINK_BUDGET_S=20
export PROCESSOR_MAX_REFLECTION_ROUNDS=2

cd dev
DATA_ROOT=../data/selftest \
python3 -B src/main.py --task all --test --out-dir ../tmp/team_real
```

建议先只放 1–2 个场景验证，再跑全量。

## 6. 回归测试

```bash
cd dev
python3 -B -m unittest \
  tests.test_runner tests.test_knowledge tests.test_reflection_live \
  tests.test_team_integration \
  tests.test_io.IoTests.test_json_syntax_encoding_and_duplicates \
  tests.test_io.IoTests.test_matrix_and_vector_shapes \
  tests.test_io.IoTests.test_result_schema_does_not_assume_index_base \
  tests.test_io.IoTests.test_formal_entry_reports_unimplemented_without_writing \
  tests.test_io.IoTests.test_validate_only_checks_inputs_without_writing_fixtures \
  tests.test_io.IoTests.test_fixture_uses_output_dir_environment \
  tests.test_io.IoTests.test_fixture_leaves_existing_output_untouched

python3 -B -m unittest tests.test_processor_runtime tests.test_processor_contract
```

当前应为 34 + 32 = 66 项通过。

## 7. Docker

```bash
docker build -t b05-dev ./dev
docker run --rm \
  -e LLM_BASE_URL -e LLM_MODEL -e LLM_API_KEY \
  -e LLM_ENABLE_THINKING=0 -e LLM_USE_JSON_SCHEMA=0 \
  -v "$PWD/data/selftest:/input:ro" \
  -v "$PWD/tmp/team_docker:/output" \
  b05-dev --task all --test --out-dir /output
```

容器内不要放 `.env`；官方评测会注入 `LLM_*`。

## 8. 迭代重点

- 算法主体：`dev/src/processor.py`
- 模型客户端：`dev/src/llm_client.py`
- 入口与 IO：`dev/src/main.py`、`dev/src/scene_io.py`
- 评分 profile：`dev/Dockerfile` 的 `PROCESSOR_RETHINK_BUDGET_S`、`PROCESSOR_MAX_REFLECTION_ROUNDS`
- 官方评分重点：20×50、200×500 两个基线用例；8 个变化用例仅参考
- 当前参考指标：10 场景 P2/Ptotal 约 87.45%，两个基线约 91.1%、93.95%

## 9. 提交前

```bash
cd dev
python3 tests/check_submission.py --help
```

代码包只包含 `Dockerfile`、`run.sh`、`requirements.txt`、`src/`，不要提交 `tests/`、`tmp/`、`.env`、`.env.local`。当前正式代码包 SHA-256：

`13207ced40a8ff23d0403a6b4b08e73c3a69d3589fb27f802e9c69e7540b6cbe`

## 10. 协作闭环（邓同学迭代用）

不要直接往集成分支推。按下面流程：

```bash
git checkout task/gradA-processor-integration-20261202
git pull
git checkout -b task/deng-algorithm-v1.1
# 修改 processor.py / llm_client.py 等
git add dev/src dev/tests
git commit -m "perf: describe the algorithm change"
git push -u origin task/deng-algorithm-v1.1
```

然后在 GitHub 上向 `task/gradA-processor-integration-20261202` 提 PR，或在群里发分支名。

每次 PR 请附：

- 改动文件与算法动机；
- 66 项回归结果；
- fake 10 场景的 P1/P2/耗时；
- 如跑真实模型，注明模型、请求次数、输出 Token 上限和 P1/P2；
- 是否改变输出格式/接口。

队长复核后再合入集成分支，更新版本号，重新构建代码包；平台提交仍由队长确认。官方自测数据和 `.env` 不进入仓库。
