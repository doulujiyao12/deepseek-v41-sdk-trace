"""Use the unchanged final-tuning capture_case with a fresh manual TRACE_ROOT."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from capture_core import capture_case

KIT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--bs', required=True, type=int, choices=range(1, 65))
    p.add_argument('--qa', action='store_true', help='Same 288-question preflight as tuning')
    a = p.parse_args()
    root = a.root
    out = root / 'run'
    assert root.is_absolute() and (root / 'instrumentation.json').is_file(), 'Start the SDK service first'
    assert not (out / 'capture-config.json').exists(), 'One BS per fresh SDK service/root, including failed attempts'
    assert not (root / 'sdk-control.json').exists()
    dataset = Path('/data/dahufeng/hy/ShareGPT_V3_unfiltered_cleaned_split.json')
    assert dataset.is_file(), dataset
    base = 'http://127.0.0.1:30000'
    with urllib.request.urlopen(base + '/get_server_info', timeout=10) as response:
        info = json.load(response)
    (out / 'server-info.json').write_text(json.dumps(info, indent=2))
    (out / 'capture-config.json').write_text(json.dumps(dict(bs=a.bs, min_bs=a.bs, steps=36,
        primary_steps=[2, 33], dp=8, case=f'manual-bs{a.bs}', qa=a.qa), indent=2))
    if a.qa:
        qa = KIT / 'qa.py'
        with (out / 'qa.log').open('w') as log:
            subprocess.run([sys.executable, str(qa), '--base-url', base, '--output', str(out / 'qa'),
                            '--answer-prefix', '--concurrency', '256', '--repeat', '8'],
                           stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
        result = json.loads((out / 'qa/summary.json').read_text())
        assert result['total'] == result['correct'] == 288, result
        print('QA PASS 288/288', flush=True)
    with urllib.request.urlopen(urllib.request.Request(base + '/flush_cache', data=b'', method='POST'), timeout=30) as response:
        (out / 'cache-flush-response.txt').write_bytes(response.read())
    # PYTHONPATH ensures bench_serving imports the same repository as the server.
    repo = json.loads((root / 'instrumentation.json').read_text())['target']
    repo = Path(repo).parents[4]
    os.environ['PYTHONPATH'] = str(repo / 'python') + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
    capture_case(root, out, 'manual', a.bs)
    (out / 'capture-done.json').write_bytes((out / f'sdk-bs{a.bs}/capture-done.json').read_bytes())
    (out / 'sdk-phase.complete').write_text('success\n')
    print('Run finish.py on hy8 HOST to finalize SDK CSV and export Chrome traces.', flush=True)


if __name__ == '__main__':
    main()
