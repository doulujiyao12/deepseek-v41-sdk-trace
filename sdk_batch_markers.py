"""Experiment-only bounded ROCm SDK tracing, with GPU run_batch boundaries."""
import ctypes,json,os,signal
from contextlib import contextmanager
from pathlib import Path
import torch
import triton
import triton.language as tl

root=Path(os.environ['SGLANG_SDK_TRACE_ROOT'])
roctx=ctypes.CDLL(os.environ.get('SDK_ROCTX_LIB','/opt/rocm/lib/librocprofiler-sdk-roctx.so'))
roctx.roctxRangePushA.argtypes=[ctypes.c_char_p]
libc=ctypes.CDLL(None)
# Called only after requests finish and the controller is stopped. libc.exit
# runs SDK C/C++ finalizers; SIGKILL would discard buffered native trace data.
signal.signal(signal.SIGUSR2,lambda *_:libc.exit(0))
state=dict(case=None,count=0,active=False)

@triton.jit
def _scheduler_run_batch_start(P):
    tl.store(P,0)

@triton.jit
def _scheduler_run_batch_end(P):
    tl.store(P+1,1)

@contextmanager
def batch_boundaries(scheduler,batch):
    if not hasattr(scheduler,'_experiment_sdk_marker'):
        with torch.cuda.stream(scheduler.forward_stream):
            scheduler._experiment_sdk_marker=torch.empty(2,device='cuda',dtype=torch.int32)
            _scheduler_run_batch_start[(1,)](scheduler._experiment_sdk_marker,num_warps=1)
            _scheduler_run_batch_end[(1,)](scheduler._experiment_sdk_marker,num_warps=1)
    try:control=json.loads((root/'sdk-control.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):control={}
    case=control.get('case')
    if case!=state['case']:
        if state['active']:roctx.roctxProfilerPause(0)
        state.update(case=case,count=0,active=False)
    eligible=(case is not None and batch.forward_mode.is_decode()
              and control.get('min_bs',control.get('bs',0))<=len(batch.reqs)<=control.get('bs',0) and state['count']<control.get('steps',36))
    if not eligible:
        if state['active']:
            # The scheduler's existing WAR fence drains the preceding forward.
            roctx.roctxProfilerPause(0);state['active']=False
            (root/'sdk-done'/f'{case}-{os.getpid()}.json').write_text(json.dumps(dict(case=case,pid=os.getpid(),steps=state['count'])))
        yield
        return
    if not state['active']:roctx.roctxProfilerResume(0);state['active']=True
    state['count']+=1
    seq=getattr(batch,'seq_lens_sum',0)
    label=f'scheduler.run_batch case={case} bs={control["bs"]} actual={len(batch.reqs)} step={state["count"]} seq={seq}'
    roctx.roctxRangePushA(label.encode())
    stream=scheduler.forward_stream;p=scheduler._experiment_sdk_marker
    with torch.cuda.stream(stream):_scheduler_run_batch_start[(1,)](p,num_warps=1)
    try:yield
    finally:
        with torch.cuda.stream(stream):_scheduler_run_batch_end[(1,)](p,num_warps=1)
        roctx.roctxRangePop()
