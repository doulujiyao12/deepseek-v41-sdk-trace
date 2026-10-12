import copy
import unittest

from analyze_sdk import derive_boundaries, stamp
from start_server import adapt_launcher


def fixture():
    kernels, hip, markers = [], [], []
    for step in range(1, 37):
        lo = step * 10000
        def kernel(name, corr, begin, end, dispatch):
            return dict(Kernel_Name=name, Correlation_Id=corr, Start_Timestamp=str(begin), End_Timestamp=str(end),
                        Thread_Id='99', Queue_Id='4', Stream_Id='750', Dispatch_Id=str(dispatch))
        def api(name, corr, begin, end):
            return dict(Function=name, Correlation_Id=corr, Start_Timestamp=str(begin), End_Timestamp=str(end), Thread_Id='99')
        kernels.extend([kernel('_scheduler_run_batch_start', f's{step}', lo, lo+10, step*10),
                        kernel('verify_a', f'v{step}', lo+200, lo+300, step*10+1),
                        kernel('verify_b', f'v{step}', lo+300, lo+400, step*10+2),
                        kernel('draft', f'd{step}', lo+600, lo+700, step*10+3),
                        kernel('_scheduler_run_batch_end', f'e{step}', lo+990, lo+1000, step*10+4)])
        hip.extend([api('hipLaunchKernel', f's{step}', lo-50, lo-40),
                    api('hipGraphLaunch', f'v{step}', lo+50, lo+60),
                    api('hipGraphLaunch', f'd{step}', lo+500, lo+510)])
        markers.append(api(f'scheduler.run_batch case=manual-bs16 bs=16 actual=16 step={step} seq=8192', f'r{step}', lo-100, lo+950))
    return kernels, hip, markers


class ProtocolTests(unittest.TestCase):
    def test_complete_span_includes_both_graphs_and_gaps(self):
        entries = derive_boundaries(*fixture(), 16, 'manual-bs16')
        self.assertEqual(len(entries), 36)
        e = entries[0]
        full = stamp(e['end'], 'End') - stamp(e['start'], 'Start')
        spans = sum(r-l for l, r in e['intervals'])
        self.assertEqual((full, spans, full-spans), (1000, 300, 700))
        self.assertEqual(e['verify'], 0)
        self.assertEqual(len([e for e in entries if 2 <= int(e['tags']['step']) <= 33]), 32)

    def test_bs_drift_is_rejected(self):
        ks, hip, markers = fixture()
        markers[4]['Function'] = markers[4]['Function'].replace('actual=16', 'actual=15')
        with self.assertRaises(AssertionError):
            derive_boundaries(ks, hip, markers, 16, 'manual-bs16')

    def test_missing_draft_graph_is_rejected(self):
        ks, hip, markers = fixture()
        hip = [h for h in hip if h['Correlation_Id'] != 'd1']
        with self.assertRaises(AssertionError):
            derive_boundaries(ks, hip, markers, 16, 'manual-bs16')

    def test_incomplete_gpu_boundaries_are_rejected(self):
        ks, hip, markers = fixture()
        ks = [k for k in ks if k['Correlation_Id'] != 'e36']
        with self.assertRaises(AssertionError):
            derive_boundaries(ks, hip, markers, 16, 'manual-bs16')

    def test_copy_preserves_launcher_except_sdk_switch(self):
        needle = 'unset SGLANG_EXPERIMENT_SDK_TRACE SGLANG_EXPERIMENT_GPU_BATCH_MARKERS'
        source = '#!/bin/bash\nexport OPT=1\n' + needle + '\nexec python3 server.py\n'
        result = adapt_launcher(source)
        self.assertEqual(result.replace('export SGLANG_EXPERIMENT_SDK_TRACE=1\n    unset SGLANG_EXPERIMENT_GPU_BATCH_MARKERS', needle), source)
        with self.assertRaises(RuntimeError):
            adapt_launcher(source + needle)


if __name__ == '__main__':
    unittest.main()
