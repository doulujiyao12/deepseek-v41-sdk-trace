"""Start the current production launcher under the final tuning SDK protocol.

Run inside the ROCm container. No GPU work is done by --check-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

KIT = Path(__file__).resolve().parent
PROJECT = Path('/data/dahufeng/deepseekv41')


def adapt_launcher(source):
    needle = 'unset SGLANG_EXPERIMENT_SDK_TRACE SGLANG_EXPERIMENT_GPU_BATCH_MARKERS'
    if source.count(needle) != 1:
        raise RuntimeError('Unsupported launcher SDK environment setup; no source changed')
    return source.replace(needle, 'export SGLANG_EXPERIMENT_SDK_TRACE=1\n    unset SGLANG_EXPERIMENT_GPU_BATCH_MARKERS')


def available_memory():
    fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(fields['MemAvailable'].split()[0]) * 1024
    base = Path('/sys/fs/cgroup')
    if (base / 'memory.max').exists():
        limit = (base / 'memory.max').read_text().strip()
        used = int((base / 'memory.current').read_text())
        if limit != 'max':
            available = min(available, max(0, int(limit) - used))
    elif (base / 'memory/memory.limit_in_bytes').exists():
        limit = int((base / 'memory/memory.limit_in_bytes').read_text())
        used = int((base / 'memory/memory.usage_in_bytes').read_text())
        if limit < 2**60:
            available = min(available, max(0, limit - used))
    else:
        raise RuntimeError('Cannot determine container memory limit')
    required = 32 * 1024**3 + 34 * 16 * 16 * 1024**2
    if available < required:
        raise RuntimeError(f'Available host/container memory {available} below SDK budget {required}')
    return dict(available_bytes=available, required_bytes=required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['TRACE_ROOT'])
    if not root.is_absolute() or root.exists():
        raise RuntimeError('TRACE_ROOT must be a fresh absolute shared path')
    if os.environ.get('PORT', '30000') != '30000':
        raise RuntimeError('The unchanged tuning capture core uses port 30000')
    repo = Path(os.environ.get('REPO_ROOT', str(PROJECT / 'sglangmain'))).resolve()
    launcher = repo / 'scripts/deepseek_v41/launch-mi355-unified-dp8tp8-standalone.sh'
    source = launcher.read_bytes()
    copied = adapt_launcher(source.decode())
    shim = Path(os.environ.get('SDK_BUFFER_SHIM', str(KIT / 'sdk-buffer-shim')))
    library = Path(os.environ.get('SDK_BUFFER_LIBRARY', str(shim / 'build/libdsv41_sdk_buffer.so')))
    if not library.is_file() or not (shim / 'prepare_experiment.py').is_file():
        raise RuntimeError(f'Missing validated SDK buffer shim: {shim}')
    profiler = shutil.which('rocprofv3')
    if not profiler:
        raise RuntimeError('rocprofv3 not on PATH')
    memory = available_memory()
    if subprocess.check_output(['stat', '-f', '-c', '%T', '/dev/shm'], text=True).strip() != 'tmpfs':
        raise RuntimeError('/dev/shm must be tmpfs')
    v = os.statvfs('/dev/shm')
    free = v.f_frsize * v.f_bavail
    if free < 2 * 1024**3:
        raise RuntimeError('Less than 2 GiB free in /dev/shm; preserve previous captures and free space first')
    subprocess.run([sys.executable, str(KIT / 'prepare.py'), '--root', str(root), '--repo', str(repo), '--check-only'], check=True)
    if args.check_only:
        print(json.dumps(dict(status='PASS', memory=memory, tmpfs_free_bytes=free,
                              launcher=str(launcher), shim=str(library), note='No source changes or GPU work'), indent=2))
        return
    # prepare.py creates TRACE_ROOT and stores the original wrapper. Any failure
    # before starting the service restores it. After launch, use finish.py.
    subprocess.run([sys.executable, str(KIT / 'prepare.py'), '--root', str(root), '--repo', str(repo)], check=True)
    out = root / 'run'
    try:
        env = os.environ.copy()
        for key in ('LD_PRELOAD', 'ROCPROF_PRELOAD', 'ROCP_TOOL_LIBRARIES'):
            env.pop(key, None)
        env.update(REPO_ROOT=str(repo), PYTHONPATH=str(KIT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else ''),
                   MODEL=env.get('MODEL', '/data1/models/DeepSeek-V4.1-Flash'),
                   SGLANG_SDK_TRACE_ROOT=str(root), SGLANG_EXPERIMENT_SDK_TRACE='1',
                   ROCPROF_AGENT_INDEX='relative', LOG_FILE=str(out / 'launcher.log'))
        tmp = Path('/dev/shm') / ('dsv41-sdk-' + hashlib.sha256(str(root).encode()).hexdigest()[:16])
        tmp.mkdir(exist_ok=False)
        env['ROCPROF_TMPDIR'] = str(tmp)
        subprocess.run([sys.executable, str(shim / 'prepare_experiment.py'), '--mode', 'on',
                        '--phase-dir', str(out), '--library', str(library),
                        '--bytes', '16777216', '--watermark', '15728640'], check=True,
                       stdout=(out / 'shim-prepare.log').open('w'))
        config = json.loads((out / 'shim-config.json').read_text())
        env.update(config['environment'])
        (out / 'launch-sdk.sh').write_text(copied)
        (out / 'launcher-original.sh').write_bytes(source)
        heads = {}
        for name, tree in [('sglangmain', repo), ('aiter', PROJECT / 'aiter')]:
            heads[name] = subprocess.check_output(['git', '-C', str(tree), 'rev-parse', 'HEAD'], text=True).strip()
            (out / f'{name}.diff').write_bytes(subprocess.check_output(['git', '-C', str(tree), 'diff', 'HEAD']))
        command = [profiler, '--preload', str(library), '--selected-regions', '--kernel-trace',
                   '--hip-runtime-trace', '--marker-trace', '--output-format', 'csv',
                   '-d', str(out / 'sdk-raw'), '--', 'bash', str(out / 'launch-sdk.sh')]
        (out / 'launch-command.json').write_text(json.dumps(command, indent=2))
        (out / 'launch-config.json').write_text(json.dumps(dict(created_ns=time.time_ns(), heads=heads,
            production_launcher=str(launcher), launcher_sha256=hashlib.sha256(source).hexdigest(),
            memory=memory, tmpfs_path=str(tmp), tmpfs_free_bytes=free,
            environment={k: v for k, v in env.items() if k.startswith(('SGLANG_', 'AITER_', 'ROCPROF_', 'DSV41_SDK_'))},
            protocol='SDK exact-loads 3 polls + 0.5s; 36 raw / steps 2..33; 16MiB buffer'), indent=2))
    except BaseException:
        subprocess.run([sys.executable, str(KIT / 'prepare.py'), '--root', str(root), '--restore'], check=True)
        raise
    print(f'SDK service log: {out}/server.log\nTRACE_ROOT={root}', flush=True)
    print('After ready, run capture.py in a second container terminal. Finish on the host.', flush=True)
    with (out / 'server.log').open('w') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
