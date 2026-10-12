# ROCprofiler SDK buffer shim 源码

这个目录是 SDK 采样入口的必需依赖。仓库只保存 C/Python 源码、CPU mock 测试、少量 MIT 许可的 SDK 头文件和 ABI 校验 SHA；不保存编译库、trace 或实验结果。

shim拦截已验证版本的 `rocprofiler_create_buffer`，将匹配的 kernel/HIP tracing buffer从64KiB调至16MiB，watermark为15MiB。不是 GPU 算子，不修改模型计算。仅匹配已核对的调用来源和buffer形状；marker tracing采用callback，不把buffer变更描述为模型加速。

## 编译

在原ROCm容器中执行，确保源代码目录已挂载：

```bash
bash sdk-buffer-shim/build.sh
```

生成 `build/libdsv41_sdk_buffer.so` 和同目录 `build-manifest.json`。需要 `cc`、`nm`、`readelf`；不需要访问GPU即可编译。父目录 `start_server.py` 默认使用此路径；`SDK_BUFFER_SHIM` 可覆盖源码目录，`SDK_BUFFER_LIBRARY` 可覆盖编译库路径。

## 兼容范围

C源码中的SDK/tool路径固定为已验证ROCm7.2.4环境。`abi/installed-abi-elf.json`保存必需的headers/ELF SHA，`prepare_experiment.py`会核对容器 `/opt/rocm` 的实际文件以及本次编译manifest。输入SHA校验不是trace结果，也不代表新的GPU运行验收。

换SDK版本或镜像不能通过删除校验来假定兼容，需要重新核对ABI、调用来源和原生采样流程。父工具使用的原镜像digest见其README。

## CPU测试

```bash
python3 -m unittest discover -s sdk-buffer-shim/tests -v
```

测试编译mock库并在普通CPU进程验证透传、来源匹配、size/watermark、深绑定负控制、参数错误与日志配对。不会加载真实ROCm/HIP/HSA/GPU库。输出位于 `cpu-test-output/`，已被 `.gitignore` 排除。

`audit_logs.py`可核对真实buffer hook日志，不能仅凭其成功证明trace完整；完整GPU边界与graph correlation由父目录分析器验证。

`include/rocprofiler-sdk/` 中的AMD头文件保留了原MIT版权及许可声明；无需包含完整SDK实现或历史证据目录。
