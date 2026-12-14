"""
Online baselines from Sec 2.3 / Table 1 of the TARDIS paper:

  - AvgInterarrival: "pairwise temporal summaries" baseline (average gap
    between occurrences of the two objects).
  - BloomCooccurrence: per-entity Bloom filter of entities seen within a
    window, mutual insertion (Sec 2.3 "Co-occurrence sketches").
  - Mithril: simplified association miner following the "recurring
    characteristic distance" idea of Mithril [45] (Sec 2.3 "Association
    mining") -- NOT a byte-exact reimplementation of the original system,
    which additionally does periodic re-mining/eviction; we keep the
    essential mechanism (per-pair recurring-distance mean/std -> a
    support/confidence-style gate) and document this simplification.
    (Originally implemented as a bucketed distance histogram; switched to
    a running mean/variance of the gap, which needs only 3 scalars/pair
    instead of n_buckets, specifically to make the fully-blind pass below
    cheap enough at multi-million-candidate-pair scale.)

All three run a single blind pass over every CANDIDATE object (count >=
min_count) with NO foreknowledge of which pairs will later be queried --
this used to be restricted to a "watched" adjacency built from the
evaluation pair list, which is a real, if convenient, unfairness: it let
these baselines skip tracking every candidate-candidate co-occurrence
that wasn't already known to matter, something TARDIS's blind embedding
never gets to do. That restriction was never actually load-bearing for
memory (a Bloom filter per candidate, or a bounded pair-count dict
identical in spirit to lib/groundtruth.py's construction, both fit
comfortably in a few GB even at millions of candidates) -- it was purely
a shortcut, and a fairness bug. This version tracks state for every
candidate object exactly as the "Full history"/ground-truth builder does
(same windowed, memory-bounded-with-pruning construction as
lib/groundtruth.py), and only looks up the queried pairs' final scores
after the full blind pass completes.
"""

import numpy as np
from numba import njit
from numba.typed import Dict
from numba.core import types

PAIR_KEY_BASE = 1 << 32  # pack (a, b) local candidate ids, a < b, as a*BASE + b


@njit(cache=True)
def _accumulate_baseline_chunk(seq_local, start, end, w,
                                bloom, bloom_bits, bloom_k, bloom_seed,
                                count_dict, gapsum_dict, gapsumsq_dict):
    for p in range(start, end):
        y = seq_local[p]
        lo = p - w
        if lo < 0:
            lo = 0
        for q in range(lo, p):
            x = seq_local[q]
            if x == y:
                continue
            a = x if x < y else y
            b = y if x < y else x
            dist = p - q
            key = a * PAIR_KEY_BASE + b
            if key in count_dict:
                count_dict[key] += 1
                gapsum_dict[key] += dist
                gapsumsq_dict[key] += dist * dist
            else:
                count_dict[key] = 1
                gapsum_dict[key] = dist
                gapsumsq_dict[key] = dist * dist
            # Bloom mutual insertion -- dense per-candidate array, no
            # pruning needed (fixed size = n_candidates * bloom_bits).
            for h in range(bloom_k):
                pos_a = (x * 2654435761 + h * 40503 + bloom_seed) % bloom_bits
                bloom[y, pos_a] = 1
                pos_b = (y * 2654435761 + h * 40503 + bloom_seed) % bloom_bits
                bloom[x, pos_b] = 1
    return count_dict, gapsum_dict, gapsumsq_dict, bloom


@njit(cache=True)
def _prune_below3(count_dict, gapsum_dict, gapsumsq_dict, min_keep):
    """Same Lossy-Counting-style bounded-memory pruning as
    lib/groundtruth.py's _prune_below, kept in sync across all three
    parallel dicts (they always share the same keyset)."""
    to_delete = []
    for key in count_dict:
        if count_dict[key] < min_keep:
            to_delete.append(key)
    for key in to_delete:
        del count_dict[key]
        del gapsum_dict[key]
        del gapsumsq_dict[key]
    return count_dict, gapsum_dict, gapsumsq_dict, len(to_delete)


@njit(cache=True)
def _lookup_batch(la, lb, count_dict, gapsum_dict, gapsumsq_dict):
    n = la.shape[0]
    count = np.zeros(n, dtype=np.int64)
    gapsum = np.zeros(n, dtype=np.float64)
    gapsumsq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        a = la[i]
        b = lb[i]
        if a < 0 or b < 0:
            continue
        lo = a if a < b else b
        hi = b if a < b else a
        key = lo * PAIR_KEY_BASE + hi
        if key in count_dict:
            count[i] = count_dict[key]
            gapsum[i] = gapsum_dict[key]
            gapsumsq[i] = gapsumsq_dict[key]
    return count, gapsum, gapsumsq


def build_fair_baseline_stats(seq_codes, min_count=5, w=200,
                               bloom_bits=256, bloom_k=4, bloom_seed=17,
                               chunk_size=300_000, max_dict_size=None,
                               memory_budget_multiplier=2,
                               prune_min_keep=2, verbose=False):
    """
    Single blind pass over every candidate object (count >= min_count),
    exactly like lib/groundtruth.py's build_cooccurrence, but additionally
    tracking gap-sum/gap-sum-of-squares per pair (for AvgInterarrival and
    the mean/std Mithril proxy) and a persistent per-candidate Bloom
    filter (for BloomCooccurrence). No evaluation pair list is involved.

    max_dict_size: cap on the number of distinct pairs tracked at once.
    If None (default), set to `memory_budget_multiplier * n_candidates` --
    i.e. a budget genuinely comparable to TARDIS's O(num_entities) sketch
    footprint, not "whatever avoids OOM". This matters: an earlier version
    used a fixed 8,000,000-pair cap that, on Experiment 2's trace, turned
    out large enough to retain essentially every pair surviving the exact
    same windowed-co-occurrence construction used to build that
    experiment's ground truth -- making AvgInterarrival/Mithril's
    "co-occurred at all" signal nearly tautological with the ground-truth
    criterion itself (the same reason Full History is excluded from
    Experiment 2's comparison: it trivially scores ~100% by construction).
    A cap genuinely proportional to num_candidates (not num_candidates^2,
    the size of the full pair space) forces real forgetting, matching
    Sec 2.3/Table 1's premise that pairwise summaries do NOT get to
    remember an unbounded number of relationships.
    """
    seq_codes = np.ascontiguousarray(seq_codes, dtype=np.int64)
    num_entities = int(seq_codes.max()) + 1
    counts = np.bincount(seq_codes, minlength=num_entities)
    candidate_mask = counts >= min_count
    candidate_codes = np.where(candidate_mask)[0]
    n_cand = len(candidate_codes)

    global_to_local = np.full(num_entities, -1, dtype=np.int64)
    global_to_local[candidate_codes] = np.arange(n_cand, dtype=np.int64)

    seq_local = np.ascontiguousarray(
        global_to_local[seq_codes[candidate_mask[seq_codes]]], dtype=np.int64)

    if max_dict_size is None:
        max_dict_size = memory_budget_multiplier * n_cand

    if verbose:
        print(f'  [fair baselines] {n_cand:,}/{num_entities:,} candidates, '
              f'{len(seq_local):,} accesses retained, pair-table cap={max_dict_size:,} '
              f'({memory_budget_multiplier}x num_candidates)')

    bloom = np.zeros((n_cand, bloom_bits), dtype=np.uint8)
    count_dict = Dict.empty(key_type=types.int64, value_type=types.int64)
    gapsum_dict = Dict.empty(key_type=types.int64, value_type=types.int64)
    gapsumsq_dict = Dict.empty(key_type=types.int64, value_type=types.int64)

    n = len(seq_local)
    n_pruned_total = 0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        count_dict, gapsum_dict, gapsumsq_dict, bloom = _accumulate_baseline_chunk(
            seq_local, start, end, w, bloom, bloom_bits, bloom_k, bloom_seed,
            count_dict, gapsum_dict, gapsumsq_dict)
        if len(count_dict) > max_dict_size:
            bar = prune_min_keep
            while len(count_dict) > max_dict_size:
                count_dict, gapsum_dict, gapsumsq_dict, n_pruned = _prune_below3(
                    count_dict, gapsum_dict, gapsumsq_dict, bar)
                n_pruned_total += n_pruned
                if n_pruned == 0:
                    bar += 1
            if verbose:
                print(f'    [{end:,}/{n:,}] OVER CAP, pruned to bar={bar}, '
                      f'dict size now {len(count_dict):,}')
        elif verbose and (start // chunk_size) % 5 == 0:
            print(f'    [{end:,}/{n:,}] dict size {len(count_dict):,} (no pruning needed)')

    if verbose:
        print(f'  [fair baselines] accumulated {len(count_dict):,} unique candidate pairs '
              f'(pruned {n_pruned_total:,} along the way)')

    return {
        'count_dict': count_dict, 'gapsum_dict': gapsum_dict, 'gapsumsq_dict': gapsumsq_dict,
        'bloom': bloom, 'bloom_bits': bloom_bits, 'bloom_k': bloom_k, 'bloom_seed': bloom_seed,
        'global_to_local': global_to_local, 'counts': counts, 'candidate_mask': candidate_mask,
        'w': w, 'trace_len': n,
    }


class PairwiseOnlineBaselines:
    """
    Fully blind (candidate-universe-wide, NOT evaluation-pair-restricted)
    AvgInterarrival / BloomCooccurrence / Mithril baselines -- see module
    docstring. `w_bloom` and `w_mithril` must match (a single shared
    window drives the one blind pass); `bucket_width`/`n_buckets` are
    accepted but unused (kept only so existing call sites that still pass
    them don't need to change), since Mithril here uses a mean/std proxy
    instead of a bucketed histogram.

    Pass `precomputed=build_fair_baseline_stats(seq, ...)` to reuse one
    blind pass across multiple evaluation pair sets (the pass depends
    only on the trace and min_count, not on which pairs are queried).
    """

    def __init__(self, seq, pairs, num_entities, min_count=5,
                 w_bloom=200, bloom_bits=256, bloom_k=4, bloom_seed=17,
                 w_mithril=200, bucket_width=10, n_buckets=40,
                 precomputed=None, verbose=False):
        assert w_bloom == w_mithril, \
            "the fair blind pass uses a single shared window for both Bloom and Mithril"
        self.pairs = np.asarray(pairs, dtype=np.int64)

        if precomputed is not None:
            self.stats = precomputed
        else:
            self.stats = build_fair_baseline_stats(
                seq, min_count=min_count, w=w_bloom,
                bloom_bits=bloom_bits, bloom_k=bloom_k, bloom_seed=bloom_seed,
                verbose=verbose)

        self.trace_len = self.stats['trace_len']

        g2l = self.stats['global_to_local']
        la = g2l[self.pairs[:, 0]]
        lb = g2l[self.pairs[:, 1]]
        self._la, self._lb = la, lb
        self._count, self._gapsum, self._gapsumsq = _lookup_batch(
            la, lb, self.stats['count_dict'], self.stats['gapsum_dict'], self.stats['gapsumsq_dict'])

    # ---- scores (higher = more related, for interarrival & mithril) ----

    def interarrival_score(self):
        """Lower average gap => more related; we return -avg_gap so that
        'higher = more related' holds uniformly across baselines. Pairs
        that never co-occurred (within the pruning-surviving state) get
        the worst possible score."""
        avg_gap = np.where(self._count > 0, self._gapsum / np.maximum(self._count, 1),
                            self.trace_len)
        return -avg_gap

    def bloom_score(self):
        """Real Bloom membership test (bidirectional AND) against the
        persistent per-candidate filters built during the blind pass --
        see module docstring; false positives are genuine hash collisions
        across the full candidate universe, not just the queried pairs."""
        bloom = self.stats['bloom']
        n_bits = bloom.shape[1]
        k_ = self.stats['bloom_k']
        seed_ = self.stats['bloom_seed']

        def member(local_owner, local_target):
            hit = np.ones(len(local_owner), dtype=bool)
            valid = (local_owner >= 0) & (local_target >= 0)
            for h in range(k_):
                pos = (local_target.astype(np.int64) * 2654435761 + h * 40503 + seed_) % n_bits
                hit &= bloom[np.clip(local_owner, 0, None), pos].astype(bool)
            return hit & valid

        a_has_b = member(self._la, self._lb)
        b_has_a = member(self._lb, self._la)
        return (a_has_b & b_has_a).astype(np.float64)

    def _mean_std(self):
        mean = np.where(self._count > 0, self._gapsum / np.maximum(self._count, 1), 0.0)
        var = np.maximum(
            np.where(self._count > 0, self._gapsumsq / np.maximum(self._count, 1) - mean ** 2, 0.0),
            0.0)
        return mean, np.sqrt(var)

    def mithril_predict(self, min_support=5, min_confidence=0.5):
        """Returns boolean array: pair discovered as an association, i.e.
        recurs at least `min_support` times at a sufficiently *consistent*
        distance (std below a confidence-derived threshold of the window
        size) -- the mean/std proxy for Mithril's "recurring characteristic
        distance" idea (see module docstring)."""
        _, std = self._mean_std()
        max_std = (1.0 - min_confidence) * self.stats['w']
        return (self._count >= min_support) & (std <= max_std)

    def mithril_score(self):
        """Continuous proxy score (higher = more support at a more
        consistent recurring distance) for ROC/threshold sweeps."""
        _, std = self._mean_std()
        return self._count / (1.0 + std)
