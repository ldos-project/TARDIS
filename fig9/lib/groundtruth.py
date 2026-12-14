"""
Offline "full-history" windowed co-occurrence builder, used for:
  (a) Experiment 2: constructing the ground-truth reference set of related
      object pairs from the complete Wikipedia CDN trace (Sec 3.4 of the
      TARDIS paper), and
  (b) Experiment 1/2: the "Full history" / "Pairwise summaries" baseline
      from Table 1 / Sec 2.3, which explicitly retains co-occurrence state.

Operational definition (documented deviation from the paper's exact
wording, which the paper itself flags as underspecified -- see the
"Jane: clarify" annotations around Sec 3.4): for object i's k-th access,
the paper counts a "hit" with j if j appears at least once within a
window of w accesses before or after it, and P(j|i) is the fraction of
i's accesses with a hit. We instead accumulate the raw co-occurrence
count

    Co(i,j) = #{(p,q) : |p-q| <= w, seq[p]=i, seq[q]=j}

via a single trailing-window scan (each unordered occurrence pair within
distance w is counted exactly once), and use the rate ratio(i,j) =
Co(i,j)/C_i as a proxy for P(j|i). The two coincide whenever a related
partner does not itself recur more than once inside a single w-window,
which holds for the overwhelming majority of accesses at w=200 on this
trace. We also restrict the window to only track objects with a global
count >= min_count ("candidates"), i.e. the window holds the last w
*candidate* accesses rather than the last w raw requests -- a further
documented simplification that keeps the accumulator's memory/compute
bounded without discarding any pair that could possibly pass the
min_count filter used by the paper anyway.
"""

import numpy as np
from numba import njit
from numba.typed import Dict
from numba.core import types

PAIR_KEY_BASE = 1 << 32  # pack (a, b), a < b < 2**32 as a*BASE + b


@njit(cache=True)
def _accumulate_chunk(seq_candidates, start, end, w, pair_dict):
    n = seq_candidates.shape[0]
    for p in range(start, end):
        y = seq_candidates[p]
        lo = p - w
        if lo < 0:
            lo = 0
        for q in range(lo, p):
            x = seq_candidates[q]
            if x == y:
                continue
            a = x if x < y else y
            b = y if x < y else x
            key = a * PAIR_KEY_BASE + b
            if key in pair_dict:
                pair_dict[key] += 1
            else:
                pair_dict[key] = 1
    return pair_dict


@njit(cache=True)
def _prune_below(pair_dict, min_keep):
    """Remove entries with count < min_keep (Lossy-Counting-style bound on
    memory: a pair that has not recurred at least min_keep times by the
    time a chunk boundary is reached is evicted; genuinely-recurring pairs
    quickly regain support and are not lost)."""
    to_delete = []
    for key in pair_dict:
        if pair_dict[key] < min_keep:
            to_delete.append(key)
    for key in to_delete:
        del pair_dict[key]
    return pair_dict, len(to_delete)


def build_cooccurrence(seq_codes, min_count=5, w=200, verbose=True,
                        chunk_size=500_000, max_dict_size=15_000_000,
                        prune_min_keep=2):
    """
    seq_codes: int64 array of factorized entity codes for the FULL request
               sequence (in original order).
    min_count: only objects with total count >= min_count are tracked
               ("candidates"); the sliding window only ever holds
               candidate accesses (see module docstring).
    w: window size (number of preceding candidate accesses considered).

    Returns:
      pair_count: dict[(a, b)] -> Co(a, b), a < b, both candidates.
      counts: np.ndarray, counts[code] = total occurrences of `code` in
              the full sequence (all objects, not just candidates).
      candidate_mask: bool array, True for codes with count >= min_count.
    """
    seq_codes = np.ascontiguousarray(seq_codes, dtype=np.int64)
    num_entities = int(seq_codes.max()) + 1
    counts = np.bincount(seq_codes, minlength=num_entities)
    candidate_mask = counts >= min_count

    seq_candidates = np.ascontiguousarray(seq_codes[candidate_mask[seq_codes]], dtype=np.int64)
    if verbose:
        print(f'  candidates: {candidate_mask.sum():,} / {num_entities:,} objects, '
              f'{len(seq_candidates):,} / {len(seq_codes):,} accesses retained')

    pair_dict = Dict.empty(key_type=types.int64, value_type=types.int64)
    n = len(seq_candidates)
    n_pruned_total = 0
    escalations = 0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        pair_dict = _accumulate_chunk(seq_candidates, start, end, w, pair_dict)
        # Only prune when the table actually exceeds the memory cap, and
        # only then evict the lowest-count entries (starting at
        # `prune_min_keep`, escalating if one pass isn't enough). We do
        # NOT prune unconditionally on every chunk boundary: a genuine but
        # infrequent relationship whose two occurrences happen to land in
        # different chunks would otherwise be evicted as a "singleton"
        # after the first chunk and never get credit for the second --
        # silently destroying exactly the low-support signal we need
        # (Co can legitimately be as low as 2). Bounding memory only on
        # actual pressure keeps genuinely sparse pairs alive far longer.
        if len(pair_dict) > max_dict_size:
            bar = prune_min_keep
            while len(pair_dict) > max_dict_size:
                pair_dict, n_pruned = _prune_below(pair_dict, bar)
                n_pruned_total += n_pruned
                if n_pruned == 0:
                    bar += 1  # nothing left at this bar; raise it
                escalations += 1
                if escalations > 1000:
                    break
            if verbose:
                print(f'    [{end:,}/{n:,}] OVER CAP, pruned down to bar={bar}, '
                      f'dict size now {len(pair_dict):,}')
        elif verbose and (start // chunk_size) % 5 == 0:
            print(f'    [{end:,}/{n:,}] dict size {len(pair_dict):,} (no pruning needed)')

    if verbose:
        print(f'  accumulated {len(pair_dict):,} unique candidate pairs '
              f'(pruned {n_pruned_total:,} singletons along the way)')

    pair_count = {}
    for key in pair_dict:
        a = key // PAIR_KEY_BASE
        b = key % PAIR_KEY_BASE
        pair_count[(int(a), int(b))] = int(pair_dict[key])

    return pair_count, counts, candidate_mask


def transition_prob_score_from_cooccurrence(pair_count, pairs):
    """
    Full History score: keeps, for every candidate, its exact windowed
    access history, then empirically estimates the same transition
    probability the ground truth is defined on (see
    lib/clickstream.ground_truth_pairs) directly from the observed trace,
    rather than from the true external relationship graph.

    For candidate x, let Co(x, z) be the observed windowed co-occurrence
    count with each other candidate z (from `pair_count`); the empirical
    out-transition estimate is P_hat(z|x) = Co(x,z) / sum_{z'} Co(x,z').
    For a queried pair (a, b), the score is
    r_hat(a,b) = max(P_hat(b|a), P_hat(a|b)) -- mirroring the ground
    truth's r_xy = max(P_xy, P_yx) exactly, just estimated from the trace.
    """
    total_cooc = {}
    for (a, b), co in pair_count.items():
        total_cooc[a] = total_cooc.get(a, 0) + co
        total_cooc[b] = total_cooc.get(b, 0) + co

    pairs = np.asarray(pairs)
    out = np.zeros(len(pairs))
    for i, (a, b) in enumerate(pairs):
        a, b = int(a), int(b)
        key = (a, b) if a < b else (b, a)
        co = pair_count.get(key, 0)
        ta, tb = total_cooc.get(a, 0), total_cooc.get(b, 0)
        p_ba = co / ta if ta > 0 else 0.0  # P_hat(b|a)
        p_ab = co / tb if tb > 0 else 0.0  # P_hat(a|b)
        out[i] = max(p_ba, p_ab)
    return out


def reference_pairs_from_cooccurrence(pair_count, counts, p_thresholds=(0.3, 0.5, 1.0)):
    """
    For each p in p_thresholds, return the set of pairs (a, b) with
    ratio(a,b) = Co(a,b)/counts[a] >= p AND ratio(b,a) = Co(a,b)/counts[b] >= p.
    Returns dict[p] -> list of (a, b) pairs (a < b).
    """
    out = {p: [] for p in p_thresholds}
    for (a, b), co in pair_count.items():
        ra = co / counts[a]
        rb = co / counts[b]
        r = min(ra, rb)
        for p in p_thresholds:
            if r >= p:
                out[p].append((a, b))
    return out
