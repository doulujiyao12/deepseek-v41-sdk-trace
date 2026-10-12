> GitHub源码版：工具目录可以是你挂载进容器的任意绝对路径，示例KIT使用hy8既有部署路径。先编译本仓库 `sdk-buffer-shim/build.sh`；QA脚本随仓库提供，不依赖历史923实验目录。

# 当前优化启动配置的手动 SDK 采样入口

2026-10-10 整理。适用 tx-mi355-hy8 的 DeepSeek-V4.1 Flash、DP8/TP8/EP1、DSpark、decode CUDA graph。沿用最终调优的 GPU marker 和 `capture_sdk_v3.py` 采样核心；启动时复制当前生产 launcher，不冻结到历史 commit，也不改生产启动脚本。每轮记录当时 SGLang/AITER HEAD、diff 和 launcher 原文件。

旧的 `perf/sdk_trace_manual` 启动参数与模型 kernel 分析检查停留在早期版本，不要用它复现最新配置。历史 `final5-sdk31-v2` 是固定源码证据的一次性 BS31 对照实验，不是通用 BS16 入口。

本入口不是在线 attach：先自行停止旧服务，容器内从 rocprofv3 启动专门的采样服务。不会替你清理其他人的 GPU 进程。采样结束后 `finish.py` 会结束这轮采样服务并恢复临时插桩，需要重新启动正常服务。

## 1. hy8 宿主机终端 A：启动 SDK 服务

先停止你原有的八卡服务，确认端口 30000 和八卡可用于本轮采样。

```bash
C=fdh_deepseekv41_main_pd_decode_20260922
KIT=/data/dahufeng/deepseekv41/perf/sdk_trace_current
TRACE_ROOT=/data/dahufeng/deepseekv41/profiles/sdk-bs16-$(date +%Y%m%d-%H%M%S)
echo "$TRACE_ROOT"
docker exec -it \
  -e TRACE_ROOT="$TRACE_ROOT" \
  -e REPO_ROOT=/data/dahufeng/deepseekv41/sglangmain \
  "$C" python3 "$KIT/start_server.py"
```

TRACE_ROOT 必须是尚不存在的绝对路径，宿主机和容器需在相同路径共享可见。记下输出的路径，另外两个终端使用同一个值。正常启动日志写入 `$TRACE_ROOT/run/server.log`，可以另开终端 `tail -f`，等服务 ready 再运行第二步。

如本来就在容器内，可直接 `export TRACE_ROOT=...; python3 "$KIT/start_server.py"`；不需要再次 docker exec。

生产配置来自：

```text
/data/dahufeng/deepseekv41/sglangmain/scripts/deepseek_v41/launch-mi355-unified-dp8tp8-standalone.sh
```

原 launcher 主动 unset SDK 变量，不能直接外层加一个 rocprofv3 就采到完整 scheduler 边界。本入口只在实验目录中的 launcher 副本，把那一行改为启用 `SGLANG_EXPERIMENT_SDK_TRACE=1`，并显式设置 REPO_ROOT 和 helper 导入路径。默认优化开关、模型、graph buckets、radix cache 等仍由当前生产 launcher 提供。当前入口固定测试端口 30000、模型 `/data1/models/DeepSeek-V4.1-Flash`、input512/output2048。

## 2. hy8 宿主机终端 B：抓每卡 BS16

```bash
C=fdh_deepseekv41_main_pd_decode_20260922
KIT=/data/dahufeng/deepseekv41/perf/sdk_trace_current
TRACE_ROOT=/替换成终端A输出的实际路径
docker exec -it "$C" python3 "$KIT/capture.py" \
  --root "$TRACE_ROOT" --bs 16 --qa
```

`--bs 16` 表示每卡16、全局128并发。先跑原调优的288题 QA，要求全部正确；然后 flush cache 一次再发压。只想抓 trace 可省略 `--qa`，仍会 flush 一次，但与带 QA 的调优服务状态不完全等价。

发压命令保持调优脚本原样：

```bash
python3 -m sglang.bench_serving \
  --backend sglang --dataset-name random --random-range-ratio 1 \
  --num-prompts 128 --max-concurrency 128 \
  --random-input 512 --random-output 2048 \
  --request-rate inf --warmup-requests 0 \
  --host 127.0.0.1 --port 30000 \
  --dataset-path /data/dahufeng/hy/ShareGPT_V3_unfiltered_cleaned_split.json \
  --model /data1/models/DeepSeek-V4.1-Flash
```

单独运行 bench 命令不会打开采样，需要第二步的控制脚本。它轮询 `/v1/loads`，必须八个 rank 同时达到精确16、连续3次满足，随后继续保持至少0.5秒才写采样控制文件。各 scheduler 独立采36个实际BS16的 decode step，步骤2～33作为固定32步统计；所有原始36步保留。不将相同本地步号直接当作八卡同一个全局 step。

抓 BS32/31/8/4/1 时只改第二步的 `--bs`，对应全局并发为 BS×8；每个 BS 必须重新走第一步，使用新的服务和 TRACE_ROOT。

## 3. hy8 宿主机：刷新数据、退出本轮服务并转换 trace

```bash
C=fdh_deepseekv41_main_pd_decode_20260922
KIT=/data/dahufeng/deepseekv41/perf/sdk_trace_current
TRACE_ROOT=/替换成终端A输出的实际路径
python3 "$KIT/finish.py" --root "$TRACE_ROOT" --container "$C"
```

需要宿主机 Docker 权限及读取 `/proc`、发送信号的权限。只处理进程环境 `SGLANG_SDK_TRACE_ROOT` 与本轮路径匹配、且采样登记的八个 scheduler。先暂停 controller，向 scheduler 的 SDK handler 发送 SIGUSR2，通过 libc.exit 刷出 SDK 原生数据并等待 scheduler 退出，再结束 controller、恢复源码并离线转换。不应对普通服务自行发送 SIGUSR2，也不要用 kill -9 代替 SDK finalization。

输出：

```text
$TRACE_ROOT/analysis/run-bs16-TP0-DP0.trace.json.gz
... TP1/DP1 到 TP7/DP7
$TRACE_ROOT/analysis/raw_steps.csv       # 八卡全部36步
$TRACE_ROOT/analysis/steps.csv           # 每卡固定steps2..33
$TRACE_ROOT/analysis/summary.json        # 每卡完整GPU step统计
$TRACE_ROOT/run/sdk-raw/                 # 原始kernel/HIP/ROCTX/agent CSV
$TRACE_ROOT/run/sdk-bs16/benchmark.log
$TRACE_ROOT/run/sdk-bs16/loads-samples.jsonl
$TRACE_ROOT/run/launch-config.json
$TRACE_ROOT/run/shim-audit/
```

在 Chrome trace 中看 GPU stream 的 `scheduler.run_batch`，其时长来自 GPU end marker 的结束时间减去 start marker 的开始时间，包括 draft、verify、两图间空隙以及 marker 本身开销；不是 CPU wrapper 时长，也不是 kernel 时间求和。保留 GPU kernel、HIP API 和 CPU ROCTX 以分析 bubble。VERIFY/DRAFT 图角色按 kernel 数量大小推断；导出器检查每步两次 hipGraphLaunch、完整 GPU 边界、实际BS与八卡物理 agent 映射，但不再强制早期40个 `_fused_mla` 的算子形态。模块归类和跨 rank step 对齐需要另行分析。

## SDK 实际启动指令与复现条件

入口内部使用：

```bash
rocprofv3 --preload $KIT/sdk-buffer-shim/build/libdsv41_sdk_buffer.so \
  --selected-regions --kernel-trace --hip-runtime-trace --marker-trace \
  --output-format csv -d "$TRACE_ROOT/run/sdk-raw" \
  -- bash "$TRACE_ROOT/run/launch-sdk.sh"
```

同时设置 `ROCPROF_AGENT_INDEX=relative`、`ROCPROF_TMPDIR` 指向新建的 `/dev/shm/dsv41-sdk-*` tmpfs 目录，以及 SDK buffer enable=1、capacity=16777216、watermark=15728640。不是默认64KiB buffer；此前默认配置造成了采样停顿，不能将两种 profiler 设置的 step 混比。本仓库提供shim源码，需要先在原容器运行 `bash "$KIT/sdk-buffer-shim/build.sh"` 编译；CPU preparation 检查实际 SDK ELF、headers、库与 build manifest；换镜像不能直接假定兼容。启动检查主机/容器可用内存至少约40.5GiB，包含原调优的32GiB预留，并要求tmpfs至少2GiB可用。tmpfs 内容保留，入口不会删除历史数据。

`prepare.py` 临时修改仓库内 `python/sglang/srt/utils/nvtx_utils.py`，helper 留在工具目录，通过 PYTHONPATH 导入。结束后检查哈希并恢复原文件；不修改模型算子或生产 launcher。失败时先自行结束本轮服务，再恢复：

```bash
python3 "$KIT/prepare.py" --root "$TRACE_ROOT" --restore
```

若 CSV 已经刷新、只需重做转换：

```bash
python3 "$KIT/analyze_sdk.py" "$TRACE_ROOT"
```

完成后重新运行正常生产启动脚本。若采样失败，不复用该 TRACE_ROOT；保留错误和原始数据。

本入口采样核心沿用已部署版本；上传副本完成CPU协议测试和shim mock测试。此次没有停止现有服务或重新执行八卡采样；本次打包没有启动模型或新增GPU采样，采样核心和marker沿用既有调优实现。
