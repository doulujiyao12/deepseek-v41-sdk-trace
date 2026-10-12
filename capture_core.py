"""SDK capture with all-eight-rank exact-BS readiness before ROCTX control.
Native marker code and complete GPU boundaries are unchanged. Run in container.
"""
from pathlib import Path
import argparse,json,re,subprocess,time,urllib.request


def wait_all_loads(proc,bs,dest):
 deadline=time.monotonic()+120
 stable=0;warm_since=None
 with (dest/'loads-samples.jsonl').open('w') as log:
  while time.monotonic()<deadline:
   if proc.poll() is not None:raise RuntimeError('Benchmark exited before all 8 ranks reached exact BS')
   ranks={};error=None
   try:
    with urllib.request.urlopen('http://127.0.0.1:30000/v1/loads?include=core&format=prometheus',timeout=2) as response:raw=response.read().decode()
    for line in raw.splitlines():
     match=re.match(r'^sglang_num_running_reqs\{([^}]*)\}\s+([0-9.eE+-]+)',line)
     if not match:continue
     rank_match=re.search(r'(?:^|,)\s*dp_rank="([0-9]+)"(?:,|$)',match[1])
     if not rank_match:continue
     rank=int(rank_match[1]);value=float(match[2])
     assert rank not in ranks and value.is_integer(),(rank,value)
     ranks[rank]=int(value)
   except Exception as exc:error=repr(exc)
   now=time.monotonic()
   exact=not error and ranks==dict.fromkeys(range(8),bs)
   if exact:
    stable+=1
    if stable>=3 and warm_since is None:warm_since=now
   else:stable=0;warm_since=None
   row=dict(monotonic_ns=time.monotonic_ns(),ranks=ranks,exact=exact,stable_polls=stable,error=error)
   log.write(json.dumps(row)+'\n');log.flush()
   if warm_since is not None and now-warm_since>=0.5:
    (dest/'readiness.json').write_text(json.dumps(row,indent=2)+'\n');return
   time.sleep(.1)
 raise RuntimeError('All-rank exact BS loads readiness timeout')


def benchmark_command(bs):
 return ['python3','-m','sglang.bench_serving','--backend','sglang','--dataset-name','random','--random-range-ratio','1',
  '--num-prompts',str(bs*8),'--max-concurrency',str(bs*8),'--random-input','512','--random-output','2048',
  '--request-rate','inf','--warmup-requests','0','--host','127.0.0.1','--port','30000',
  '--dataset-path','/data/dahufeng/hy/ShareGPT_V3_unfiltered_cleaned_split.json','--model','/data1/models/DeepSeek-V4.1-Flash']


def capture_case(root,out,phase,bs):
 case=f'{phase}-bs{bs}';dest=out/f'sdk-bs{bs}';dest.mkdir()
 control=root/'sdk-control.json'
 assert not control.exists(),'Previous SDK control still exists'
 assert not list((root/'sdk-done').glob(f'{case}-*.json')),'Existing done data for this unique case'
 cmd=benchmark_command(bs);(dest/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
 print('START',case,flush=True)
 with (dest/'benchmark.log').open('x') as f:
  proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
  try:
   wait_all_loads(proc,bs,dest)
   # This is the first control write: benchmark is running and ALL ranks have
   # held exact BS for the same readiness/warmup interval as Event v2.
   config=dict(case=case,bs=bs,min_bs=bs,steps=36)
   temp=root/'sdk-control.tmp';temp.write_text(json.dumps(config));temp.replace(control)
   (dest/'control-enabled.json').write_text(json.dumps(dict(control=config,monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns()),indent=2)+'\n')
   assert proc.wait(timeout=300)==0,(case,'benchmark failed')
  finally:
   try:
    if proc.poll() is None:
     proc.terminate()
     try:proc.wait(timeout=10)
     except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
   finally:control.unlink(missing_ok=True)
 done=sorted((root/'sdk-done').glob(f'{case}-*.json'))
 assert len(done)==8,(case,'not all eight schedulers completed exact-BS capture',len(done))
 records=[json.loads(path.read_text()) for path in done]
 assert len({r['pid'] for r in records})==8,(case,'duplicate scheduler PIDs')
 assert all(r['case']==case and r['steps']==36 for r in records),(case,records)
 (dest/'capture-done.json').write_text(json.dumps(records,indent=2)+'\n')
 print('COMPLETE',case,flush=True)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('phase');parser.add_argument('--qa',action='store_true');parser.add_argument('--bs',nargs='+',type=int,required=True);a=parser.parse_args()
 assert re.fullmatch('[a-zA-Z0-9_.-]+',a.phase)
 assert all(1<=b<=64 for b in a.bs) and len(a.bs)==len(set(a.bs))
 root=Path(__file__).resolve().parent.parent;out=root/a.phase;assert out.is_dir()
 assert not (root/'sdk-control.json').exists()
 (root/'sdk-done').mkdir(exist_ok=True)
 for _ in range(180):
  try:
   with urllib.request.urlopen('http://127.0.0.1:30000/get_server_info',timeout=2) as r:info=json.load(r)
   break
  except Exception:time.sleep(5)
 else:raise RuntimeError('readiness timeout')
 (out/'sdk-server-info.json').write_text(json.dumps(info,indent=2)+'\n')
 if a.qa:
  with (out/'qa.log').open('x') as f:
   result=subprocess.run(['python3',str(Path(__file__).resolve().parent / 'qa.py'),'--base-url','http://127.0.0.1:30000','--output',str(out/'qa'),
    '--answer-prefix','--concurrency','256','--repeat','8'],stdout=f,stderr=subprocess.STDOUT,timeout=600)
  assert result.returncode==0,'QA failed'
  qa=json.loads((out/'qa'/'summary.json').read_text())
  assert qa['total']==288 and qa['correct']==288,qa
  print('QA PASS 288/288',flush=True)
 # Same cache treatment: one flush after QA; none between BS cases.
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:30000/flush_cache',data=b'',method='POST'),timeout=30) as r:r.read()
 try:
  for bs in a.bs:capture_case(root,out,a.phase,bs)
 finally:(root/'sdk-control.json').unlink(missing_ok=True)
 (out/'sdk-phase.complete').write_text('success\n')

if __name__=='__main__':main()
