#!/usr/bin/env python3
"""
Reproduce Table 5: average relative miss-ratio reduction of LRUForgive over LRU and of
S3FIFOForgive over S3-FIFO, per workload, at a cache size of 1% of the trace's unique
objects (object sizes ignored), with the per-workload hyperparameters in params.json.

For every selected trace this runs four cachesim simulations (lru, LRUForgiveEmbCache,
s3fifo, s3fifoforgive-embcache) and records each miss ratio in results/per_trace.csv.
The per-trace reduction is (base_mr - forgive_mr) / base_mr * 100; Table 5 reports its
mean over the evaluation traces of each workload (see summarize_table5.py).

  python3 run_table5.py                      # all downloaded traces (split=eval if known)
  python3 run_table5.py --workloads wiki_text meta_cdn
  python3 run_table5.py --quick              # kick-the-tires: 2M requests of cache-t-00
  python3 run_table5.py --jobs 16            # parallel simulations (default: #cores)

Completed (trace, algorithm) runs are cached in results/per_trace.csv and skipped on re-run.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from download_traces import local_path, read_manifest  # noqa: E402

CACHESIM = os.path.join(HERE, 'libCacheSim', '_build', 'bin', 'cachesim')
FIELDS = ['workload', 'trace', 'algo', 'params', 'n_req', 'miss_ratio', 'runtime_s']
MR_RE = re.compile(r'cache size\s+\S+,\s+(\d+) req, miss ratio\s+([0-9.]+)')


def eviction_params(wp, emb_budget):
    s = f"lr={wp['lr']},ctx-speed={wp['ctx_speed']:.4g},max-emb-entries={int(emb_budget)}x"
    if wp.get('threshold') is not None:
        s += f",threshold={wp['threshold']}"
    return s


def run_one(trace_path, algo, ratio, params, max_req, timeout):
    cmd = [CACHESIM, trace_path, 'oracleGeneral', algo, str(ratio), '--ignore-obj-size=true',
           '--num-thread=1']
    if params:
        cmd += ['-e', params]
    if max_req:
        cmd += ['-n', str(max_req)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, time.time() - t0, 'timeout'
    m = MR_RE.search(p.stdout + p.stderr)
    if not m:
        return None, None, time.time() - t0, (p.stdout + p.stderr)[-500:]
    return int(m.group(1)), float(m.group(2)), time.time() - t0, None


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--params', default=os.path.join(HERE, 'params.json'))
    ap.add_argument('--workloads', nargs='*')
    ap.add_argument('--traces', nargs='*')
    ap.add_argument('--split', default='eval', help="manifest split to run ('eval', 'tune', 'all')")
    ap.add_argument('--policies', nargs='*', default=['LRUForgive', 'S3FIFOForgive'])
    ap.add_argument('--max-req', type=int, default=None, help='truncate every trace (testing only)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--timeout', type=int, default=6 * 3600)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--quick', action='store_true', help='2M requests of wiki_text cache-t-00 only')
    args = ap.parse_args()

    if not os.path.exists(CACHESIM):
        sys.exit('cachesim not built; run ./setup_libcachesim.sh first')
    if args.quick:
        args.workloads, args.traces, args.max_req, args.split = ['wiki_text'], ['cache-t-00'], 2_000_000, 'all'
        if args.out == os.path.join(HERE, 'results'):
            args.out = os.path.join(HERE, 'results_quick')
    cfg = json.load(open(args.params))
    ratio, budget = cfg['cache_size_ratio'], cfg['emb_budget']

    rows = read_manifest()
    if args.workloads:
        rows = [r for r in rows if r['workload'] in args.workloads]
    if args.traces:
        rows = [r for r in rows if r['trace'] in args.traces]
    if args.split != 'all':
        # unknown split ('TODO') is treated as eval so the script is usable before splits are filled in
        rows = [r for r in rows if r['split'] in (args.split, 'TODO')]
    present = [r for r in rows if os.path.exists(local_path(r))]
    for r in rows:
        if r not in present:
            print(f"[missing] {r['trace']} -- run: python3 download_traces.py --traces {r['trace']}")
    if not present:
        sys.exit('no traces available')

    os.makedirs(args.out, exist_ok=True)
    out_csv = os.path.join(args.out, 'per_trace.csv')
    # (trace, algo, params) already simulated in this output dir; use a separate --out when
    # changing --max-req so truncated and full runs never mix.
    done = set()
    if os.path.exists(out_csv):
        done = {(d['trace'], d['algo'], d['params']) for d in csv.DictReader(open(out_csv))}

    jobs = []
    for r in present:
        for pol in args.policies:
            pc = cfg['policies'][pol]
            wp = pc['workloads'][r['workload']]
            if wp.get('threshold') is None:
                print(f"[warn] {pol}/{r['workload']}: threshold not set in params.json, using libCacheSim default 0.4")
            for algo, params in ((pc['baseline_algo'], ''), (pc['algo'], eviction_params(wp, budget))):
                jobs.append((r, algo, params))
    # dedupe identical simulations
    seen, uniq = set(), []
    for r, algo, params in jobs:
        k = (r['trace'], algo, params)
        if k not in seen:
            seen.add(k)
            uniq.append((r, algo, params))
    todo = [j for j in uniq if (j[0]['trace'], j[1], j[2]) not in done]
    print(f'{len(present)} traces, {len(uniq)} simulations, {len(uniq) - len(todo)} cached, {len(todo)} to run '
          f'with {args.jobs} parallel jobs')

    new_file = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f, ThreadPoolExecutor(args.jobs) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = {ex.submit(run_one, local_path(r), algo, ratio, params, args.max_req, args.timeout): (r, algo, params)
                for r, algo, params in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r, algo, params = futs[fut]
            n_req, mr, rt, err = fut.result()
            if err:
                print(f'[{i}/{len(todo)}] FAILED {r["trace"]} {algo}: {err}')
                continue
            w.writerow(dict(workload=r['workload'], trace=r['trace'], algo=algo, params=params,
                            n_req=n_req, miss_ratio=mr, runtime_s=round(rt, 1)))
            f.flush()
            print(f'[{i}/{len(todo)}] {r["workload"]:<14} {r["trace"]:<32} {algo:<24} mr={mr:.4f} ({rt:.0f}s)')

    subprocess.run([sys.executable, os.path.join(HERE, 'summarize_table5.py'), out_csv,
                    '--params', args.params])


if __name__ == '__main__':
    main()
