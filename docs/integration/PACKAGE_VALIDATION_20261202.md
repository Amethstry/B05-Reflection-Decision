# 代码包提交前验证（2026-12-02）

对象：`知行智策队_代码_v1.0.zip`  
SHA-256：`47c8b1cbc5a1170e8fff35e7a6d166ba8fa74f25829cc351e157f3c5b8cae0e7`

## 1. 包内容

代码包共 13 个文件：

- 根目录：`Dockerfile`、`run.sh`、`requirements.txt`、`README.md`、`.dockerignore`
- 源码：`src/` 下 8 个 Python 模块，含 `main.py`、`processor.py`、`llm_client.py`
- 不含 `tests/`、`tmp/`、`.env`、`.env.local`、自测数据或日志
- 扫描未发现 `/home/sc` 本地路径、内部网关地址、`LLM_API_KEY=` 硬编码

## 2. 依赖

`requirements.txt`：

```text
numpy==1.26.4
scipy==1.13.1
```

两者均为 BSD-3-Clause，提供 Python 3.11 的 manylinux wheel；Dockerfile 使用 `python:3.11-slim`，`pip install -r requirements.txt` 在干净构建中成功。

## 3. 干净目录构建

把提交 zip 解压到空目录后，直接执行：

```bash
docker build -t b05-pkg-clean .
docker run --rm --network none \
  -e PROCESSOR_FAKE_LLM=1 -e PROCESSOR_RETHINK_BUDGET_S=2 \
  -v <input>:/input:ro -v <output>:/output \
  b05-pkg-clean --task all --test --out-dir /output
```

结果：构建成功，`main` 返回 0，写出 `norethink/` 和 `rethink/` 两份同名 JSON。说明包不依赖仓库里的 `dev/` 之外文件，也没有本地路径泄漏。

## 4. 官方模型格式

官方模板规定 OpenAI 兼容接口，环境变量为：

- `LLM_BASE_URL`
- `LLM_API_KEY`
- `LLM_MODEL`
- `LLM_USE_JSON_SCHEMA`
- `LLM_ENABLE_THINKING`

本地 mock 网关验证结果：

- 请求路径：`/v1/chat/completions`
- 鉴权头：`Authorization: Bearer <key>`
- 请求体字段：`model`、`messages`、`max_tokens`、`enable_thinking`
- `LLM_USE_JSON_SCHEMA=0` 时不发送 `response_format`
- 返回内容可解析为 JSON 对象，`usage` 和 `finish_reason` 被记录

`LLM_BASE_URL` 按官方模板填到 `/v1` 为止，客户端自动拼接 `/chat/completions`；不要填完整 endpoint，否则会重复。

## 5. 官方环境差异风险

- 如果官方把 `LLM_USE_JSON_SCHEMA` 设为 `1`，客户端会发送 `response_format`；需要网关实际支持 JSON Schema。若网关不支持，应让平台设为 `0`，否则模型调用会退化为纯算法兜底。
- `LLM_ENABLE_THINKING` 由官方注入；本地为 `0`。若官方设为 `1`，输出 Token 和延迟会增加，可能触及 512 上限。
- Dockerfile 默认 `PROCESSOR_RETHINK_BUDGET_S=20`、`PROCESSOR_MAX_REFLECTION_ROUNDS=2`；官方如注入同名环境变量会覆盖。
- 官方评测机需要能访问 `LLM_BASE_URL`；代码不直连外部平台，只走注入网关。
- 本次干净包测试使用 fake advisor，没有新增真实模型调用；真实 Qwen 已在开发镜像上完成验证。

## 6. 结论

代码包是自包含的，依赖、入口、输出路径和官方 `LLM_*` 调用格式均通过本地干净构建与 mock 网关检查。没有发现“本地路径/密钥/开发目录”导致官方无法运行的问题。剩余不确定性主要是官方网关对 `response_format` 和 `thinking` 的支持，以及官方评测机网络，不是代码包结构问题。
