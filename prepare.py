"""Apply/restore the experiment-only wrapper, preserving the exact original file."""
import argparse, ctypes, hashlib, json, os, socket
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--repo',type=Path)
p.add_argument('--check-only',action='store_true')
p.add_argument('--restore',action='store_true')
a=p.parse_args();root=a.root
if not root.is_absolute():raise SystemExit('TRACE_ROOT must be absolute and shared between host/container')
if a.restore:
    meta=json.loads((root/'instrumentation.json').read_text())
    target=Path(meta['target']);original=(root/'nvtx_utils.before.py').read_bytes()
    current=target.read_bytes()
    if current==original:print('Wrapper already restored');raise SystemExit(0)
    if hashlib.sha256(current).hexdigest()!=meta['patched_sha256']:
        raise SystemExit('Source changed after instrumentation; refusing to overwrite it')
    target.write_bytes(original);print('Restored',target);raise SystemExit(0)
if root.exists():raise SystemExit(f'Refusing to reuse existing TRACE_ROOT: {root}')
if a.repo is None:raise SystemExit('--repo required')
target=a.repo.resolve()/'python/sglang/srt/utils/nvtx_utils.py';original=target.read_bytes();s=original.decode()
if 'SGLANG_EXPERIMENT_SDK_TRACE' in s:raise SystemExit('SDK wrapper already present; restore the earlier experiment first')
needle='''            with profile_range(debug_name, color=color, nvtx_enabled=nvtx_enabled):
                return func(*args, **kwargs)'''
replacement='''            with profile_range(debug_name, color=color, nvtx_enabled=nvtx_enabled):
                if (debug_name == "scheduler.run_batch"
                    and os.environ.get("SGLANG_EXPERIMENT_SDK_TRACE") == "1"):
                    from sdk_batch_markers import batch_boundaries
                    with batch_boundaries(args[0], args[1]):
                        return func(*args, **kwargs)
                return func(*args, **kwargs)'''
if s.count(needle)!=1:raise SystemExit('This SGLang nvtx_utils.py needs a version-specific adapter; no file modified')
s=s.replace(needle,replacement)
if '\nimport os\n' not in s:
    if '\nimport logging\n' not in s:raise SystemExit('Unsupported import layout; no file modified')
    s=s.replace('\nimport logging\n','\nimport logging\nimport os\n',1)
compile(s,str(target),'exec')
lib=ctypes.CDLL(os.environ.get('SDK_ROCTX_LIB','/opt/rocm/lib/librocprofiler-sdk-roctx.so'))
for symbol in ['roctxRangePushA','roctxRangePop','roctxProfilerResume','roctxProfilerPause']:getattr(lib,symbol)
# Do not silently replace a service already occupying the requested port.
with socket.socket() as sock:sock.bind(('0.0.0.0',int(os.environ.get('PORT','30000'))))
if a.check_only:print('Preflight passed; no source changed');raise SystemExit(0)
root.mkdir(parents=True);(root/'run').mkdir();(root/'sdk-done').mkdir()
(root/'nvtx_utils.before.py').write_bytes(original)
(root/'instrumentation.json').write_text(json.dumps(dict(target=str(target),patched_sha256=hashlib.sha256(s.encode()).hexdigest()),indent=2))
target.write_text(s)
print('Installed temporary SDK wrapper:',target)
