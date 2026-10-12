"""Convert full SDK GPU scheduler boundaries without pinning old kernel routes.

Keep all 36 steps; primary statistics always use steps 2..33. Never pool equal
local step numbers across ranks into a supposed globally synchronized step.
"""
import bisect
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def stamp(row, edge):
    return int(row[edge + '_Timestamp'])


def derive_boundaries(kernels, hip, markers, bs, case):
    hipmap = collections.defaultdict(list)
    bycorr = collections.defaultdict(list)
    for h in hip:
        hipmap[h['Correlation_Id']].append(h)
    for k in kernels:
        bycorr[k['Correlation_Id']].append(k)
    ranges = [r for r in markers if r['Function'].startswith('scheduler.run_batch case=')]
    starts = sorted((k for k in kernels if k['Kernel_Name'] == '_scheduler_run_batch_start'), key=lambda k: stamp(k, 'Start'))
    ends = sorted((k for k in kernels if k['Kernel_Name'] == '_scheduler_run_batch_end'), key=lambda k: stamp(k, 'Start'))
    assert len(starts) == len(ends) == 36, ('Expected 36 complete GPU boundary pairs', len(starts), len(ends))
    result = []
    for start in starts:
        hosts = hipmap[start['Correlation_Id']]
        assert len(hosts) == 1 and hosts[0]['Thread_Id'] == start['Thread_Id'], 'Marker/HIP correlation is ambiguous'
        host = hosts[0]
        annotations = [r for r in ranges if r['Thread_Id'] == host['Thread_Id'] and
                       stamp(r, 'Start') <= stamp(host, 'Start') <= stamp(r, 'End')]
        assert len(annotations) == 1, 'Missing or ambiguous CPU ROCTX annotation'
        ann = annotations[0]
        tags = dict(re.findall(r'(case|bs|actual|step|seq)=([^ ]+)', ann['Function']))
        assert tags['case'] == case and int(tags['bs']) == int(tags['actual']) == bs, tags
        following = [e for e in ends if e['Queue_Id'] == start['Queue_Id'] and stamp(e, 'Start') >= stamp(start, 'End')]
        assert following, 'Missing GPU end marker'
        end = following[0]
        lo, hi = stamp(start, 'Start'), stamp(end, 'End')
        assert hi > lo and not any(s['Queue_Id'] == start['Queue_Id'] and lo < stamp(s, 'Start') < stamp(end, 'Start') for s in starts), 'Crossed or partial GPU boundaries'
        launches = [h for h in hip if h['Function'] == 'hipGraphLaunch' and h['Thread_Id'] == ann['Thread_Id'] and
                    stamp(ann, 'Start') <= stamp(h, 'Start') < stamp(ann, 'End')]
        launches.sort(key=lambda h: stamp(h, 'Start'))
        assert len(launches) == 2, ('Expected verify + draft graph', tags, len(launches))
        graphs = [sorted(bycorr[h['Correlation_Id']], key=lambda k: stamp(k, 'Start')) for h in launches]
        assert all(graphs) and len(graphs[0]) != len(graphs[1]), 'Missing graph kernels or ambiguous verify/draft classification'
        intervals = [(min(stamp(k, 'Start') for k in g), max(stamp(k, 'End') for k in g)) for g in graphs]
        assert all(lo <= l <= r <= hi for l, r in intervals), 'Graph extends outside scheduler GPU boundary'
        assert intervals[0][1] <= intervals[1][0], 'Overlapping graphs require separate analysis'
        verify = 0 if len(graphs[0]) > len(graphs[1]) else 1
        result.append(dict(tags=tags, start=start, end=end, annotation=ann, graphs=graphs,
                           launches=launches, intervals=intervals, verify=verify))
    result.sort(key=lambda e: int(e['tags']['step']))
    assert [int(e['tags']['step']) for e in result] == list(range(1, 37)), 'Missing or duplicate local steps'
    assert len({e['end']['Dispatch_Id'] for e in result}) == 36, 'Reused GPU end marker'
    return result


def event(name, cat, pid, tid, lo, hi, args):
    return dict(ph='X', name=name, cat=cat, pid=pid, tid=tid, ts=lo / 1000, dur=(hi-lo) / 1000, args=args)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root):
    cfg = json.loads((root / 'run/capture-config.json').read_text())
    mappings = json.loads((root / 'run/scheduler-pids.json').read_text())
    assert len(mappings) == 8 and len({m['namespace_pid'] for m in mappings}) == 8
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    allrows = []
    summaries = []
    physical_agents = []
    ranks = []
    for m in mappings:
        rank = int(re.search(r'DP(\d+)', m['command'])[1])
        tp = int(re.search(r'TP(\d+)', m['command'])[1])
        assert tp == rank, ('This tool expects DP8/TP8/EP1', m)
        ranks.append(rank)
        pid = m['namespace_pid']
        paths = list((root / 'run/sdk-raw').rglob(f'{pid}_kernel_trace.csv'))
        assert len(paths) == 1, (pid, paths)
        path = paths[0]
        kernels = sorted(read(path), key=lambda k: stamp(k, 'Start'))
        hip = read(path.with_name(f'{pid}_hip_api_trace.csv'))
        markers = read(path.with_name(f'{pid}_marker_api_trace.csv'))
        assert all(int(h['Process_Id']) == pid for h in hip + markers), 'SDK PID mapping mismatch'
        agents = read(path.with_name(f'{pid}_agent_info.csv'))
        ids = {re.fullmatch(r'Agent (\d+)', k['Agent_Id'])[1] for k in kernels}
        assert len(ids) == 1, 'One scheduler should use one GPU'
        used = [a for a in agents if a['Logical_Node_Id'] in ids]
        assert len(used) == 1 and used[0]['Agent_Type'] == 'GPU' and used[0]['Name'] == 'gfx950'
        gpu = used[0]
        physical_agents.append((gpu['Domain'], gpu['Location_Id'], gpu['Gpu_Id']))
        entries = derive_boundaries(kernels, hip, markers, cfg['bs'], cfg['case'])
        times = [stamp(k, 'Start') for k in kernels]
        tracepid = 900000 + rank
        trace = [dict(ph='M', name='process_name', pid=tracepid, tid=0, args=dict(name=f'GPU DP{rank}/TP{tp}'))]
        queues = {}
        rankrows = []
        for entry in entries:
            tags, start, end, ann = (entry[n] for n in ('tags', 'start', 'end', 'annotation'))
            lo, hi = stamp(start, 'Start'), stamp(end, 'End')
            intervals = entry['intervals']
            vi, di = entry['verify'], 1 - entry['verify']
            spans = [(r-l)/1e6 for l, r in intervals]
            step = int(tags['step'])
            row = dict(rank=rank, tp=tp, step=step, primary=2 <= step <= 33, bs=cfg['bs'], actual_bs=int(tags['actual']),
                       gpu_scheduler_ms=(hi-lo)/1e6, verify_span_ms=spans[vi], draft_span_ms=spans[di],
                       outside_graph_spans_ms=((hi-lo)/1e6-sum(spans)),
                       before_first_graph_ms=(intervals[0][0]-lo)/1e6,
                       between_graphs_ms=(intervals[1][0]-intervals[0][1])/1e6,
                       after_last_graph_ms=(hi-intervals[1][1])/1e6,
                       marker_ms=((stamp(start,'End')-lo)+(hi-stamp(end,'Start')))/1e6,
                       verify_kernels=len(entry['graphs'][vi]), draft_kernels=len(entry['graphs'][di]),
                       graph_order='verify,draft' if vi == 0 else 'draft,verify',
                       gpu_start_ns=lo, gpu_end_ns=hi, cpu_start_ns=stamp(ann,'Start'), cpu_end_ns=stamp(ann,'End'),
                       seq_sum=int(tags['seq']), queue_id=start['Queue_Id'], stream_id=start['Stream_Id'])
            rankrows.append(row)
            allrows.append(row)
            trace.append(event('scheduler.run_batch', 'gpu_user_annotation', tracepid, int(start['Queue_Id']), lo, hi,
                               dict(rank=rank, bs=cfg['bs'], actual_bs=int(tags['actual']), step=step, primary=row['primary'],
                                    derived_from='SDK GPU boundary kernels; includes marker overhead')))
            trace.append(event(ann['Function'], 'user_annotation', pid, int(ann['Thread_Id']), stamp(ann,'Start'), stamp(ann,'End'), {}))
            for k in kernels[bisect.bisect_left(times, lo):bisect.bisect_left(times, hi)]:
                queue = int(k['Queue_Id'])
                queues[queue] = k['Stream_Id']
                trace.append(event(k['Kernel_Name'], 'kernel', tracepid, queue, stamp(k,'Start'), stamp(k,'End'), dict(k)))
            for h in hip:
                if stamp(ann,'Start') <= stamp(h,'Start') < stamp(ann,'End'):
                    trace.append(event(h['Function'], 'hip_runtime_api', pid, int(h['Thread_Id']), stamp(h,'Start'), stamp(h,'End'), dict(h)))
            for role, gi in [('VERIFY', vi), ('DRAFT', di)]:
                l, r = intervals[gi]
                trace.append(event(role, 'gpu_user_annotation', tracepid, int(start['Queue_Id']), l, r,
                                   dict(step=step, inferred_from='larger graph kernel count = verify', kernels=len(entry['graphs'][gi]))))
        for queue, stream in queues.items():
            trace.append(dict(ph='M', name='thread_name', pid=tracepid, tid=queue, args=dict(name=f'GPU stream {stream} / queue {queue}')))
        view = out / f'run-bs{cfg["bs"]}-TP{tp}-DP{rank}.trace.json.gz'
        with gzip.open(view, 'wt') as f:
            json.dump(dict(displayTimeUnit='ms', traceEvents=trace, metadata=dict(source=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), primary_steps=[2,33],
                annotation_origin='derived from SDK markers, not native Kineto', raw_steps_kept=36)), f)
        primary = [r for r in rankrows if r['primary']]
        values = [r['gpu_scheduler_ms'] for r in primary]
        summary = dict(rank=rank, bs=cfg['bs'], raw_steps=36, primary_steps=32, mean_ms=statistics.mean(values),
                       median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values), trace=str(view), gpu_agent=gpu)
        summaries.append(summary)
        print(json.dumps({k:v for k,v in summary.items() if k != 'gpu_agent'}), flush=True)
    assert sorted(ranks) == list(range(8)) and len(set(physical_agents)) == 8, 'Expected 8 distinct ranks and GPUs'
    write_csv(out / 'raw_steps.csv', allrows)
    write_csv(out / 'steps.csv', [r for r in allrows if r['primary']])
    (out / 'summary.json').write_text(json.dumps(dict(ranks=summaries,
        note='Per-rank local steps only. No global step ID is recorded; no unaudited cross-rank maximum aggregation.'), indent=2))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 analyze_sdk.py TRACE_ROOT')
    analyze(Path(sys.argv[1]))
