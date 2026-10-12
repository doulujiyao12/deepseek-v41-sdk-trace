"""HOST only: flush this SDK service, restore instrumentation, and convert traces."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--container',required=True)
a=p.parse_args();root=a.root;out=root/'run';kit=Path(__file__).resolve().parent
assert root.is_absolute()
assert (out/'sdk-phase.complete').exists(),'Capture must finish successfully before shutdown'
assert not (out/'sdk-flush.complete').exists(),'Already flushed; run analyze_sdk.py directly to re-analyze'
cfg=json.loads((out/'capture-config.json').read_text())
registered={r['pid'] for r in json.loads((out/'capture-done.json').read_text())}
lines=subprocess.check_output(['docker','top',a.container,'-eo','pid,ppid,args'],text=True).splitlines()[1:]
schedulers=[];parents=[];others=[]
for line in lines:
    fields=line.split(None,2)
    if len(fields)!=3:continue
    pid=int(fields[0]);cmd=fields[2]
    try:env=Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
    except FileNotFoundError:continue
    if f'SGLANG_SDK_TRACE_ROOT={root}'.encode() not in env:continue
    if cmd.startswith('sglang::scheduler'):
        status=Path(f'/proc/{pid}/status').read_text()
        ns=int(next(s for s in status.splitlines() if s.startswith('NSpid:')).split()[-1])
        assert ns in registered,('No SDK handler confirmed for scheduler',pid,ns)
        schedulers.append(dict(host_pid=pid,namespace_pid=ns,command=cmd))
    elif cmd.startswith('sglang::data_parallel_controller') or (' -m sglang.launch_server ' in cmd and not cmd.startswith('bash')):
        parents.append(pid)
    elif cmd.startswith('sglang::'):others.append(pid)
assert len(schedulers)==8 and parents,('Expected one eight-rank SDK service',schedulers,parents)
(out/'scheduler-pids.json').write_text(json.dumps(schedulers,indent=2))
print('Flushing and ending ONLY the SDK service with TRACE_ROOT:',root,flush=True)
try:
    for pid in parents:os.kill(pid,signal.SIGSTOP)
    for row in schedulers:os.kill(row['host_pid'],signal.SIGUSR2)
    for _ in range(120):
        done={int(f.name.split('_')[0]) for f in (out/'sdk-raw').rglob('*_agent_info.csv')}
        if all(row['namespace_pid'] in done for row in schedulers):break
        time.sleep(.5)
    else:raise RuntimeError('SDK flush incomplete; preserve files and inspect service processes')
    deadline=time.monotonic()+120
    while True:
        pending=[]
        for row in schedulers:
            try:status=Path(f'/proc/{row["host_pid"]}/status').read_text()
            except FileNotFoundError:continue
            state=next(s for s in status.splitlines() if s.startswith('State:'))
            if not state.split()[1].startswith('Z'):pending.append(row['host_pid'])
        if not pending:break
        if time.monotonic()>=deadline:raise RuntimeError(('Schedulers did not finish native SDK finalization',pending))
        time.sleep(.2)
    for row in schedulers:
        files=list((out/'sdk-raw').rglob(f'{row["namespace_pid"]}_kernel_trace.csv'))
        assert len(files)==1 and files[0].stat().st_size>1000000,(row,files)
finally:
    for pid in parents:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
for pid in parents+others:
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
(out/'sdk-flush.complete').write_text('success\n')
subprocess.run([sys.executable,str(kit/'prepare.py'),'--root',str(root),'--restore'],check=True)
subprocess.run([sys.executable,str(kit/'analyze_sdk.py'),str(root)],check=True)
print('Trace directory:',root/'analysis')
print('The profiling service has ended. Start your normal server again when needed.')
