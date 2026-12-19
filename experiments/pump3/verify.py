"""Recompute Pump3 scores and check archived replay and kernel summaries on CPU."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
repo = here.parents[1]
sys.path.insert(0, str(repo))
from framework import compare, score

results = repo / 'results/pump3'
perf = results / 'performance'
profile = results / 'profiling'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def check():
    if not __debug__:
        raise RuntimeError('Run without -O to enable checks.')
    trace = (perf / 'fixed.jsonl').read_bytes()
    assert hashlib.sha256(trace).hexdigest() == read(profile / 'experiment.json')['workload_sha256']
    assert len(trace.splitlines()) == 30
    episodes = rows(results / 'behavior.csv')
    assert len(episodes) == 6
    with TemporaryDirectory() as tmp:
        for row in episodes:
            episode = results / 'behavior' / row['run']
            actual = score.score_run(here / 'scenarios/public', here / 'scenarios/gt',
                                     episode / 'run_log.jsonl', Path(tmp) / 'score.json')
            assert actual == read(episode / 'score.json'), row['run']
            for key, value in row.items():
                if key != 'run':
                    data = actual['overall']
                    assert float(value) == (data['proactive_performance_score']['q_pro']
                                            if key == 'q_pro' else data[key]), key
        off, on = [results / 'behavior' / f'{m}_s3_r1' for m in ('off', 'on')]
        for c in (1, 4, 8):
            report = compare.compare_runs(
                off / 'run_summary.json', on / 'run_summary.json', Path(tmp) / 'compare.json',
                off / 'run_log.jsonl', on / 'run_log.jsonl', off / 'score.json', on / 'score.json',
                perf / f'off_c{c}.json', perf / f'on_c{c}.json')
            assert report == read(perf / f'compare{c}.json'), c
            t = report['latency_and_throughput']
            print(f"C{c} P50 TTFT (ms): {t['off_median_ttft_ms']} -> {t['on_median_ttft_ms']}")
    trials = rows(perf / 'trials.csv')
    summary = rows(perf / 'summary.csv')
    assert len(trials) == 30 and len(summary) == 6
    for row in summary:
        group = [t for t in trials if (t['cache'], t['concurrency']) == (row['cache'], row['concurrency'])]
        assert len(group) == 5 and sum(int(t['ok_requests']) for t in group) == 300
        agg = read(perf / f"{row['cache']}_c{row['concurrency']}.json")['aggregate']
        assert agg['total_timed_requests'] == agg['ok_requests'] == 300
        assert math.isclose(float(row['rps_pooled']), 300000 / agg['total_wall_ms'], rel_tol=1e-7)
        for key in ('median_ttft_ms', 'p95_ttft_ms', 'p99_ttft_ms'):
            assert float(row[key+'_pooled']) == agg[key]
    kernels = rows(profile / 'reviewed_kernel_categories.csv')
    cases = rows(profile / 'reviewed_kernel_case_summary.csv')
    assert len(cases) == 6
    for case in cases:
        group = [k for k in kernels if k['case'] == case['case']]
        total = sum(float(k['summed_duration_us']) for k in group)
        prefix = sum(float(k['summed_duration_us']) for k in group if k['reviewed_category'] == 'Prefix attention')
        assert math.isclose(total/1e6, float(case['summed_kernel_duration_s']))
        assert math.isclose(100*prefix/total, float(case['prefix_share_of_summed_kernel_duration_pct']))
    print('Verified 6 behavior scores, 3 comparisons, 30 trials, 1,800 requests and 6 kernel summaries.')


if __name__ == '__main__':
    check()
