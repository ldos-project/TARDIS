"""
Experiment 1: build a synthetic request trace whose *generating* process is
a real, known latent relationship graph (Wikipedia Clickstream referrer ->
resource transitions: https://meta.wikimedia.org/wiki/Research:Wikipedia_clickstream),
then ask whether online temporal-relationship methods can recover that
known graph from the trace alone.

This inverts Experiment 2's methodology: instead of deriving "ground truth"
relationships from the same trace we test on (Sec 3.4's offline reference
set), the ground truth here is an independent, externally-known graph, and
the trace is a realization of it. Recovery accuracy is therefore not
inflated by any shared derivation between ground truth and trace.
"""

import numpy as np
import pandas as pd


def load_clickstream_graph(tsv_gz_path, min_weight=10):
    """
    Parse a Wikimedia Clickstream TSV dump and keep only real article ->
    article navigation edges (type == 'link'); pseudo-referrers such as
    other-search / other-external / other-empty are dropped since they do
    not correspond to a system "entity" with its own access history.
    """
    df = pd.read_csv(tsv_gz_path, sep='\t', names=['prev', 'curr', 'type', 'n'],
                      compression='gzip' if str(tsv_gz_path).endswith('.gz') else None)
    df = df[(df['type'] == 'link') & (df['n'] >= min_weight)].copy()

    nodes = pd.unique(pd.concat([df['prev'], df['curr']], ignore_index=True))
    node_id = {name: i for i, name in enumerate(nodes)}
    df['prev_id'] = df['prev'].map(node_id)
    df['curr_id'] = df['curr'].map(node_id)

    num_nodes = len(nodes)
    return df, node_id, nodes, num_nodes


def build_transition_table(df, num_nodes):
    """Row-normalized out-transition probabilities per source node, as a
    CSR-like structure for fast weighted sampling."""
    df = df.sort_values('prev_id')
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    counts = df.groupby('prev_id').size()
    counts = counts.reindex(range(num_nodes), fill_value=0).values
    indptr[1:] = np.cumsum(counts)

    targets = df['curr_id'].to_numpy(dtype=np.int64)
    weights = df['n'].to_numpy(dtype=np.float64)

    cum_probs = np.empty_like(weights)
    for i in range(num_nodes):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            w = weights[s:e]
            cum_probs[s:e] = np.cumsum(w) / w.sum()

    return indptr, targets, cum_probs


def generate_session_trace(indptr, targets, cum_probs, num_nodes,
                            n_requests=3_000_000, n_concurrent_sessions=200,
                            session_len_mean=8, start_weights=None, seed=0):
    """
    Simulate `n_concurrent_sessions` interleaved random-walk "users" over
    the clickstream transition graph, round-robin style, each emitting one
    request per turn (directly mirroring the paper's own theoretical model
    of a stream that interleaves activity from several latent Markov
    chains, Sec 3.2). A session restarts from a fresh random start node
    (weighted by `start_weights`, e.g. total incoming external/search
    traffic, or uniform if None) whenever it hits a dead end or completes
    a geometric-length session.

    Returns: seq (int64 array of node ids, length n_requests).
    """
    rng = np.random.default_rng(seed)
    if start_weights is None:
        start_probs = None
    else:
        start_probs = start_weights / start_weights.sum()

    def sample_start():
        if start_probs is None:
            return rng.integers(0, num_nodes)
        return rng.choice(num_nodes, p=start_probs)

    def sample_next(node):
        s, e = indptr[node], indptr[node + 1]
        if e == s:
            return -1
        u = rng.random()
        # binary search in cum_probs[s:e]
        local = np.searchsorted(cum_probs[s:e], u, side='right')
        local = min(local, e - s - 1)
        return targets[s + local]

    cur_node = np.full(n_concurrent_sessions, -1, dtype=np.int64)
    remaining = np.zeros(n_concurrent_sessions, dtype=np.int64)

    seq = np.empty(n_requests, dtype=np.int64)
    for i in range(n_requests):
        s = i % n_concurrent_sessions
        if cur_node[s] == -1 or remaining[s] <= 0:
            cur_node[s] = sample_start()
            remaining[s] = rng.geometric(1.0 / session_len_mean)
        seq[i] = cur_node[s]
        nxt = sample_next(cur_node[s])
        if nxt == -1:
            cur_node[s] = -1  # dead end -> restart next turn
        else:
            cur_node[s] = nxt
        remaining[s] -= 1

    return seq


def ground_truth_pairs(df, node_id, p_levels=(0.3, 0.5, 1.0)):
    """
    Build the true (undirected) related-pair set at increasing minimum
    transition probability, rather than raw clickstream weight. Raw weight
    conflates "related" with "popular": a hub article accumulates large
    edge weights from many referrers simply because it is heavily
    trafficked overall, not because any one referrer is specifically
    related to it.

    For each retained directed edge x -> y, P_{xy} = c_{xy} / sum_z c_{xz}
    (the out-transition probability from x, normalized over x's retained
    outgoing edges only -- the same denominator used to build the random
    walk's transition table). For an unordered pair (x, y), define
    r_{xy} = max(P_{xy}, P_{yx}): visiting *either* page gives at least
    probability r_{xy} of visiting the other at the next step of that
    session. Using the max (rather than the min) allows a strong one-way
    relationship to count -- requiring the min would demand strong
    transitions in both directions.

    p_levels mirrors Sec 3.4's p in {0.3, 0.5, 1.0} "difficulty" sweep:
    (x, y) is related at level p if r_{xy} >= p.
    Returns dict[p] -> set of (a, b) with a < b.
    """
    out_total = df.groupby('prev_id')['n'].sum().to_dict()

    # P_{xy} for every retained directed edge x -> y
    r = {}
    for prev_id, curr_id, n in zip(df['prev_id'], df['curr_id'], df['n']):
        p_xy = n / out_total[prev_id]
        a, b = (prev_id, curr_id) if prev_id < curr_id else (curr_id, prev_id)
        key = (a, b)
        if key not in r or p_xy > r[key]:
            r[key] = p_xy

    out = {}
    for p in p_levels:
        out[p] = {pair for pair, r_xy in r.items() if r_xy >= p}
    return out
