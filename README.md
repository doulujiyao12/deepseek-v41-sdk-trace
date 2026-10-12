# DeepSeek V4.1 Flash ROCm SDK trace 工具

采集 MI355X / SGLang DP8/TP8/EP1、DSPARK、decode CUDA graph 的原生 ROCprofiler SDK 时间线，导出完整 GPU `scheduler.run_batch`、kernel、HIP API 和 ROCTX 信息。

本仓库只包含小型脚本、说明、buffer shim源码与CPU测试；没有模型权重、trace、采样结果、编译库或登录凭据。完整三终端步骤见 [使用说明](docs/HY8_USAGE.md)。

## 环境

使用匹配的 SGLang/AITER 仓库与 ROCm 容器。原镜像为：

```text
lmsysorg/sglang-rocm@sha256:33c1c6fb49cade4880edd8939ec8646274b555543f3f659c67cbb9315ec0eaca
```

模型、SGLang/AITER源码、数据集与新TRACE_ROOT必须在宿主机/容器共享可见。默认源码与模型路径沿用hy8部署，可通过环境变量覆盖工具支持的参数；这不是裸上游SGLang的完整部署仓库。

SDK shim绑定已核对的ROCm7.2.4 ABI，原SHA校验输入只保留需要的字段。SDK版本不同不能据此假定兼容。默认工具使用端口30000，执行前自行确认端口与八卡可用。

## 安装

把仓库放到共享目录，例如 `/data/dahufeng/deepseekv41/perf/sdk_trace_current`，或自行设置KIT。已经部署的同名目录不要直接覆盖；可clone到另一个目录并修改KIT。

在匹配容器内、仓库根目录编译小型buffer shim：

```bash
bash sdk-buffer-shim/build.sh
```

编译生成 `sdk-buffer-shim/build/libdsv41_sdk_buffer.so` 及build-manifest，均被gitignore排除。`SDK_BUFFER_SHIM`可覆盖shim目录；`SDK_BUFFER_LIBRARY`可指定已有匹配编译库。

## 采样流程

1. `start_server.py`：复制当前自包含生产launcher，在临时hook下用rocprofv3启动专用采样服务。
2. `capture.py --root "$TRACE_ROOT" --bs 16 --qa`：每卡BS16、全局128；精确负载预热后采36步。
3. 宿主机 `finish.py --root "$TRACE_ROOT" --container "$C"`：刷出本轮数据，结束本轮服务，恢复临时hook并转换trace。

它不是给现有普通服务在线attach的工具。根目录`prepare.py`临时修改当前repo的`nvtx_utils.py`；恢复有SHA检查，不修改模型算子和生产launcher。具体命令及失败处理请按[使用说明](docs/HY8_USAGE.md)操作。

主统计是每rank固定steps2–33的完整GPU跨度，再对八rank等权；包括draft、verify及同一步内图外工作/间隙。`scheduler.run_batch`可视区间由GPU start/end marker派生，不是原生Kineto annotation或kernel时长求和。保留所有原始36步，不扣marker，不删慢步。详细kernel/HIP tracing会影响执行，不能与无profiler Events跨模式相减。

## 本轮BS16优化开关

默认复制原 `launch-mi355-unified-dp8tp8-standalone.sh`，不会自动使用新增的BS16实验包装脚本，也不支持Events工具的OPT_PRESET。若需要本轮最终候选，应在启动采样服务的docker exec中显式传入：

```text
SGLANG_HIP_BS16_SHARED_DOWN_REDUCE=1
SGLANG_HIP_BS16_DRAFT_PROJECTION=1
SGLANG_HIP_BS16_ENGRAM_GATE=1
AITER_DSV41_BS16_STAGE1_LATE_A_NOPAD=1
SGLANG_HIP_BS16_LATE_RECAPTURE=1
SGLANG_HIP_BS16_LATE_RECAPTURE_POOL=shared
AITER_DSV41_BS16_POOL1M=0
SGLANG_HIP_BS16_WOB_MHC_EPILOGUE=0
```

对照两侧保持源码、上下文、graph桶、输入输出、并发、QA及种子一致，切换开关要重新启动或捕图。这里仅列环境值，不会执行任何服务操作。

## 离线测试

```bash
python3 -m unittest -v test_protocol.py
python3 -m unittest discover -s sdk-buffer-shim/tests -v
```

这两组测试不启动服务、不初始化GPU。第一组检查完整边界、实际BS、两张图与launcher副本；第二组使用CPU mock库检查buffer hook和审计。编译测试需要cc及基础binutils。

打包只把QA与shim依赖改成仓库相对路径，计时marker、边界解析和采样核心保持。此次没有新增GPU采样。AMD SDK头文件的原MIT版权与许可声明保留在源文件中。
