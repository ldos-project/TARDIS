#!/usr/bin/env python3
"""
Reproduce Figure 9 of the TARDIS paper (Sec. 3.4): accuracy of recovering latent
Wikipedia-clickstream relationships from an interleaved request stream.

Pipeline
  1. Load the Finnish Wikipedia clickstream dump (2025-08, bundled in data/),
     keep article->article `link` edges with weight >= 10.
  2. Generate a 3M-request trace by simulating 20 concurrent random-walk browsing
     sessions over the clickstream graph, interleaved round-robin (seed 0).
  3. Reference ("related") pairs at level p: r_xy = max(P_xy, P_yx) >= p,
     p in {0.3, 0.5, 1.0}, restricted to articles visited >= 5 times.
  4. Build the baselines' state with one blind pass over the trace:
       FullHistory / AvgInterarrival / Bloom / Mithril, all capped at the same
       pair-table budget (10M pairs by default).
  5. For each p and each negative-sampling scheme (uniform / popularity-weighted),
     build a balanced 50/50 labeled set, tune each method with Optuna on one half
     and report accuracy on the other half.

Outputs (in --out, default results/):
  fig9_results.json   accuracy (%) per level x sampling scheme x method
  fig9.pdf / fig9.png the figure
  fig9_raw.pkl        full result dicts (best params, thresholds, train/test acc)

Usage
  python run_fig9.py            # full run, ~40 min, ~11 GB peak RAM
  python run_fig9.py --quick    # smoke test, ~3 min, ~2 GB RAM (numbers NOT comparable)
"""

import argparse
import json
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lib.baselines import build_fair_baseline_stats  # noqa: E402
from lib.clickstream import (build_transition_table, generate_session_trace,  # noqa: E402
                             ground_truth_pairs, load_clickstream_graph)
from lib.eval_pipeline import run_method_battery  # noqa: E402
from lib.groundtruth import build_cooccurrence  # noqa: E402

METHOD_ORDER = ['FullHistory', 'AvgInterarrival', 'Bloom', 'Mithril', 'TARDIS']
P_LEVELS = (0.3, 0.5, 1.0)


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    return r / (1024 ** 3) if sys.platform == 'darwin' else r / (1024 ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clickstream', default=os.path.join(HERE, 'data', 'clickstream-fiwiki-2025-08.tsv.gz'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--n-requests', type=int, default=3_000_000)
    ap.add_argument('--n-sessions', type=int, default=20)
    ap.add_argument('--window', type=int, default=200, help='co-occurrence window (requests) for baselines')
    ap.add_argument('--pair-cap', type=int, default=10_000_000,
                    help='max #pairs retained by the pairwise baselines (shared state budget)')
    ap.add_argument('--chunk-size', type=int, default=10_000)
    ap.add_argument('--n-trials', type=int, default=15, help='Optuna trials per tuned method')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: 300k requests, 1M-pair cap, 3 trials')
    args = ap.parse_args()

    if args.quick:
        args.n_requests, args.pair_cap, args.n_trials = 300_000, 1_000_000, 3
        if args.out == os.path.join(HERE, 'results'):
            args.out = os.path.join(HERE, 'results_quick')
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    # ---- 1-2. clickstream graph + synthetic interleaved trace ----
    print(f'[1/5] Loading clickstream graph from {args.clickstream}')
    df, node_id, _, num_nodes = load_clickstream_graph(args.clickstream, min_weight=10)
    print(f'      {num_nodes:,} articles, {len(df):,} link edges (weight >= 10)')
    indptr, targets, cum_probs = build_transition_table(df, num_nodes)

    print(f'[2/5] Generating trace: {args.n_requests:,} requests, {args.n_sessions} interleaved sessions')
    t0 = time.time()
    seq = generate_session_trace(indptr, targets, cum_probs, num_nodes,
                                 n_requests=args.n_requests, n_concurrent_sessions=args.n_sessions,
                                 session_len_mean=8, seed=args.seed)
    counts = np.bincount(seq, minlength=num_nodes)
    candidates = np.where(counts >= 5)[0]
    print(f'      done in {time.time()-t0:.0f}s; {len(candidates):,} articles visited >= 5 times')

    # ---- 3. reference pairs ----
    refs_raw = ground_truth_pairs(df, node_id, p_levels=P_LEVELS)
    refs = {}
    for p in P_LEVELS:
        # keep the set's iteration order (deterministic for int tuples): it fixes the order of the
        # labeled dataset and hence the train/test split used in the paper's run
        refs[p] = [(int(a), int(b)) for a, b in refs_raw[p] if counts[a] >= 5 and counts[b] >= 5]
        print(f'[3/5] p >= {p}: {len(refs_raw[p]):,} related pairs, {len(refs[p]):,} with both ends visited >= 5x')

    # ---- 4. baselines' state (one blind pass each, same pair budget) ----
    print(f'[4/5] FullHistory co-occurrence table (w={args.window}, cap={args.pair_cap:,} pairs)')
    t0 = time.time()
    pc, gc, _ = build_cooccurrence(seq, min_count=5, w=args.window, verbose=False,
                                   chunk_size=args.chunk_size, max_dict_size=args.pair_cap,
                                   prune_min_keep=2)
    print(f'      {len(pc):,} pairs in {time.time()-t0:.0f}s (peak RSS {peak_rss_gb():.1f} GB)')

    print(f'      AvgInterarrival/Bloom/Mithril blind pass (cap={args.pair_cap:,} pairs)')
    t0 = time.time()
    pob = build_fair_baseline_stats(seq, min_count=5, w=args.window, bloom_bits=256, bloom_k=4,
                                    bloom_seed=17, chunk_size=args.chunk_size,
                                    max_dict_size=args.pair_cap, verbose=False)
    print(f'      {len(pob["count_dict"]):,} pairs in {time.time()-t0:.0f}s (peak RSS {peak_rss_gb():.1f} GB)')

    # ---- 5. tune + evaluate every method ----
    raw, summary = {}, {}
    for p in P_LEVELS:
        print(f'[5/5] p >= {p}: {len(refs[p]):,} positives')
        raw[p] = run_method_battery(
            seq, num_nodes, refs[p], candidates, counts,
            neg_modes=('uniform', 'popularity'), n_trials=args.n_trials, seed=args.seed,
            include_full_history=True, full_history_cache=(pc, gc),
            pob_kwargs=dict(w_bloom=args.window, bloom_bits=256, bloom_k=4, bloom_seed=17,
                            w_mithril=args.window, bucket_width=10, n_buckets=40),
            pob_cache=pob, tardis_d_choices=(4, 8, 16), verbose=True)
        summary[str(p)] = {
            mode: {m: round(100 * raw[p][mode][m]['test_accuracy'], 1) for m in METHOD_ORDER}
            for mode in ('uniform', 'popularity')
        }

    # drop optuna Study objects (not picklable across versions) before saving
    for p in raw:
        for mode in ('uniform', 'popularity'):
            for m in METHOD_ORDER:
                raw[p][mode][m].pop('study', None)
    with open(os.path.join(args.out, 'fig9_raw.pkl'), 'wb') as f:
        pickle.dump(raw, f)
    meta = {k: v for k, v in vars(args).items()}
    meta['n_positive'] = {str(p): len(refs[p]) for p in P_LEVELS}
    meta['runtime_s'] = round(time.time() - t_start)
    with open(os.path.join(args.out, 'fig9_results.json'), 'w') as f:
        json.dump({'accuracy_pct': summary, 'config': meta}, f, indent=2)

    print('\nTest accuracy (%):')
    print(f'{"p":>6} {"negatives":<11}' + ''.join(f'{m:>16}' for m in METHOD_ORDER))
    for p in P_LEVELS:
        for mode in ('uniform', 'popularity'):
            print(f'{p:>6} {mode:<11}' + ''.join(f'{summary[str(p)][mode][m]:>16.1f}' for m in METHOD_ORDER))

    from plot_fig9 import plot
    plot(os.path.join(args.out, 'fig9_results.json'), os.path.join(args.out, 'fig9'))
    print(f'\nTotal runtime {(time.time()-t_start)/60:.1f} min, peak RSS {peak_rss_gb():.1f} GB')


if __name__ == '__main__':
    main()
