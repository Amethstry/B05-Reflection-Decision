# 选手方案镜像（通用模版）
# 构建需联网（拉取 python 基础镜像 + pip 安装依赖）
#
FROM python:3.11-slim

WORKDIR /app/program

# 先装依赖（利用 Docker 层缓存，改代码不用重装）
COPY requirements.txt /app/program/requirements.txt
RUN pip install --no-cache-dir -r /app/program/requirements.txt

# 复制选手代码（测试数据不进镜像，运行时只读挂载到 /input）
COPY . /app/program/solution/

# 保证入口脚本可执行
RUN chmod +x /app/program/solution/run.sh

WORKDIR /app/program/solution

# 数据挂载点
ENV DATA_ROOT=/input

# Score profile: two reflection rounds with a 20s per-scene budget.
# The code defaults stay at three rounds / 30s and can be restored by env.
ENV PROCESSOR_RETHINK_BUDGET_S=20
ENV PROCESSOR_MAX_REFLECTION_ROUNDS=2
ENV PROCESSOR_PAIR_SWAP_EVERY=10

# 入口：run.sh 里调用选手代码，可传参覆盖
ENTRYPOINT ["/app/program/solution/run.sh"]
CMD ["--task", "all"]
