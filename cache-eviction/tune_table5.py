#!/usr/bin/env python3
"""
Hyperparameter search for Table 5 (produces the values in Table 8 of the paper plus the
forgiveness threshold tau), following the paper's tuning scripts
(libCacheSim/scripts/tune_lru_embcache.py for LRUForgive, tune_multi_trace.py for S3FIFOForgive):

  * Optuna TPE sampler, seed 42
  * objective: mean relative miss-ratio reduction over the workload's 'tune' traces
  * search space: lr (alpha) in [0.01, 0.5] log, ctx-speed in [1e-7, 1e-3] log, threshold in [0.3, 0.95]
  * cache size 1% of unique objects, object sizes ignored, sketch budget 5x cache capacity

The best parameters are written back into params.json (lr, ctx_speed, lambda, threshold).

  # full search as in the paper (500 trials per workload and policy; expensive)
  python3 tune_table5.py --workloads wiki_text --policies LRUForgive --n-trials 500

  # cheaper: keep alpha/lambda from Table 8 and search only the threshold
  python3 tune_table5.py --threshold-only --n-trials 30

  # cheaper still: tune on the first N requests of each tuning trace
  python3 tune_table5.py --threshold-only --max-req 20000000
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from download_traces import local_path, read_manifest  # noqa: E402
from run_table5 import CACHESIM, run_one  # noqa: E402


def lam_from_ctx(c):
    return -math.log(1 - 10 * c) / 20


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--params', default=os.path.join(HERE, 'params.json'))
    ap.add_argument('--workloads', nargs='*')
    ap.add_argument('--policies', nargs='*', default=['LRUForgive', 'S3FIFOForgive'])
    ap.add_argument("--n-trials", type=int, default=None, help="default: 500, or 30 with --threshold-only")
    ap.add_argument('--n-parallel-trials', type=int, default=4)
    ap.add_argument('--jobs-per-trial', type=int, default=4, help='parallel simulations within a trial')
    ap.add_argument('--threshold-only', action='store_true',
                    help='keep lr/ctx_speed from params.json and search only the threshold')
    ap.add_argument('--max-req', type=int, default=None)
    ap.add_argument('--timeout', type=int, default=6 * 3600)
    ap.add_argument('--dry-run', action='store_true', help='print best params but do not update params.json')
    args = ap.parse_args()

    if args.n_trials is None:
        args.n_trials = 30 if args.threshold_only else 500
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if not os.path.exists(CACHESIM):
        sys.exit('cachesim not built; run ./setup_libcachesim.sh first')

    cfg = json.load(open(args.params))
    ratio, budget = cfg['cache_size_ratio'], cfg['emb_budget']
    rows = [r for r in read_manifest() if r['split'] == 'tune']
    workloads = args.workloads or sorted({r['workload'] for r in rows})

    for pol in args.policies:
        pc = cfg['policies'][pol]
        for wl in workloads:
            traces = [local_path(r) for r in rows if r['workload'] == wl]
            missing = [t for t in traces if not os.path.exists(t)]
            if missing or not traces:
                print(f'[skip] {pol}/{wl}: {len(missing)} tuning traces missing (download_traces.py --workloads {wl})')
                continue
            fixed = pc['workloads'][wl]
            print(f'=== {pol} / {wl}: {len(traces)} tuning traces, {args.n_trials} trials'
                  f'{" (threshold only)" if args.threshold_only else ""}')

            with ThreadPoolExecutor(len(traces)) as ex:
                base = list(ex.map(lambda t: run_one(t, pc['baseline_algo'], ratio, '', args.max_req, args.timeout)[1],
                                   traces))

            def objective(trial):
                if args.threshold_only:
                    lr, ctx = fixed['lr'], fixed['ctx_speed']
                else:
                    lr = trial.suggest_float('lr', 0.01, 0.5, log=True)
                    ctx = trial.suggest_float('ctx_speed', 1e-7, 1e-3, log=True)
                th = trial.suggest_float('threshold', 0.3, 0.95)
                params = f'lr={lr},ctx-speed={ctx:.4g},threshold={th:.4f},max-emb-entries={int(budget)}x'
                with ThreadPoolExecutor(args.jobs_per_trial) as ex:
                    mrs = list(ex.map(lambda t: run_one(t, pc['algo'], ratio, params, args.max_req, args.timeout)[1],
                                      traces))
                imps = [(b - m) / b * 100 for b, m in zip(base, mrs) if b and m is not None]
                return sum(imps) / len(imps) if imps else -100.0

            t0 = time.time()
            study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=args.n_trials, n_jobs=args.n_parallel_trials,
                           callbacks=[lambda s, t: print(f'  trial {t.number:>3}: {t.value:+.3f}% '
                                                         f'(best {s.best_value:+.3f}%) {t.params}')])
            best = study.best_params
            new = dict(fixed)
            if not args.threshold_only:
                new['lr'] = round(best['lr'], 4)
                new['ctx_speed'] = float(f"{best['ctx_speed']:.4g}")
                new['lambda'] = float(f"{lam_from_ctx(best['ctx_speed']):.4g}")
            new['threshold'] = round(best['threshold'], 4)
            new['tuned_avg_improvement_pct'] = round(study.best_value, 3)
            print(f'  best {study.best_value:+.3f}% with {new} ({(time.time()-t0)/60:.1f} min)')
            if not args.dry_run:
                cfg = json.load(open(args.params))  # re-read: other tuning runs may have written
                cfg['policies'][pol]['workloads'][wl] = new
                with open(args.params, 'w') as f:
                    json.dump(cfg, f, indent=2)


if __name__ == '__main__':
    main()
