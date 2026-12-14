"""
Shared evaluation harness for both experiments: builds a balanced labeled
pair dataset (positives from a ground-truth relation + sampled negatives,
uniform or popularity-weighted), splits it into a tuning/held-out split,
and wraps Optuna-based hyperparameter search for each baseline so that
reported accuracy is always on pairs the search did not see.

This directly resolves (with an explicit, documented choice) the "Jane:
clarify" ambiguities left open in the TARDIS paper around Sec 3.4:
  - negative pairs are sampled 1:1 against positives (a balanced task), and
  - hyperparameter tuning and reported accuracy use disjoint pair splits.
"""

import time
import numpy as np
import optuna

from lib.tardis_sketch import TardisSketch
from lib.baselines import PairwiseOnlineBaselines, build_fair_baseline_stats
from lib.groundtruth import build_cooccurrence, transition_prob_score_from_cooccurrence

optuna.logging.set_verbosity(optuna.logging.WARNING)


def sample_negative_pairs(positive_pairs, candidate_codes, n_negatives, mode='uniform',
                           popularity_weights=None, seed=0, max_tries_factor=20):
    """
    positive_pairs: iterable of (a, b), a < b -- excluded from sampling.
    candidate_codes: array of codes eligible to be sampled as endpoints.
    mode: 'uniform' or 'popularity' (sample endpoints weighted by
          popularity_weights, e.g. access counts).
    """
    rng = np.random.default_rng(seed)
    pos_set = set(positive_pairs)
    candidate_codes = np.asarray(candidate_codes)
    n_cand = len(candidate_codes)

    if mode == 'popularity':
        w = np.asarray(popularity_weights, dtype=np.float64)
        w = w / w.sum()

    negatives = set()
    tries = 0
    max_tries = n_negatives * max_tries_factor
    while len(negatives) < n_negatives and tries < max_tries:
        batch = n_negatives - len(negatives)
        if mode == 'uniform':
            idx_a = rng.integers(0, n_cand, size=batch)
            idx_b = rng.integers(0, n_cand, size=batch)
        else:
            idx_a = rng.choice(n_cand, size=batch, p=w)
            idx_b = rng.choice(n_cand, size=batch, p=w)
        a = candidate_codes[idx_a]
        b = candidate_codes[idx_b]
        for x, y in zip(a, b):
            if x == y:
                continue
            lo, hi = (x, y) if x < y else (y, x)
            pair = (int(lo), int(hi))
            if pair in pos_set or pair in negatives:
                continue
            negatives.add(pair)
            if len(negatives) >= n_negatives:
                break
        tries += batch
    return list(negatives)


def build_labeled_dataset(positive_pairs, candidate_codes, counts_by_global_code,
                           neg_mode='uniform', seed=0):
    """
    counts_by_global_code: full-size array indexed by global entity code
    (same convention as elsewhere); internally subset to candidate_codes'
    order for popularity-weighted sampling.
    Returns (pairs: (N,2) int64 array, labels: (N,) int array).
    """
    positive_pairs = list(positive_pairs)
    popularity_weights = np.asarray(counts_by_global_code)[candidate_codes]
    negatives = sample_negative_pairs(positive_pairs, candidate_codes, len(positive_pairs),
                                       mode=neg_mode, popularity_weights=popularity_weights,
                                       seed=seed)
    pairs = np.array(positive_pairs + negatives, dtype=np.int64)
    labels = np.array([1] * len(positive_pairs) + [0] * len(negatives), dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(len(labels))
    return pairs[perm], labels[perm]


def train_test_split(pairs, labels, test_frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(labels)
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return (pairs[train_idx], labels[train_idx]), (pairs[test_idx], labels[test_idx])


def make_pair_lookup(all_pairs):
    """Map (a, b) -> row index into `all_pairs` (as stored, a<b assumed)."""
    return {(int(a), int(b)): i for i, (a, b) in enumerate(all_pairs)}


def subset_scores(all_pairs, all_scores, query_pairs):
    """Reorder/select precomputed full-array scores to match query_pairs."""
    lookup = make_pair_lookup(all_pairs)
    idx = np.array([lookup[(int(a), int(b))] for a, b in query_pairs])
    return all_scores[idx]


def best_threshold_accuracy(scores, labels):
    """
    Optimal-threshold binary classification accuracy for a scalar score
    (higher = more likely positive). O(n log n) via a sorted sweep.
    Returns (best_threshold, best_accuracy).
    """
    order = np.argsort(scores)
    s = scores[order]
    y = labels[order]
    n = len(y)
    total_pos = y.sum()
    # threshold below all scores (predict everything positive)
    best_acc = total_pos / n
    best_thr = -np.inf
    # sweep: predict positive iff score >= s[i]; as i increases, items
    # before i become negatives.
    cum_pos_before = np.cumsum(y)  # positives with score <= s[i]
    for i in range(n):
        thr = s[i]
        # predict positive for score >= thr: correct positives = total_pos - (pos with score < thr)
        pos_before = cum_pos_before[i - 1] if i > 0 else 0
        neg_before = i - pos_before
        correct = (total_pos - pos_before) + neg_before
        acc = correct / n
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
    return best_thr, best_acc


def accuracy_at_threshold(scores, labels, threshold):
    pred = (scores >= threshold).astype(int)
    return float((pred == labels).mean())


def accuracy_of_prediction(pred, labels):
    return float((np.asarray(pred).astype(int) == labels).mean())


def tune_and_evaluate_continuous(score_fn, train, test, n_trials=20, seed=0, param_space=None,
                                  study_name=None):
    """
    score_fn(trial, pairs) -> np.ndarray of scores (higher = more related).
    param_space: callable(trial) -> dict of sampled hyperparams (for
                 logging); score_fn itself should call trial.suggest_*.
    Returns dict with best hyperparams, tuned threshold, train accuracy,
    and held-out test accuracy.
    """
    train_pairs, train_labels = train
    test_pairs, test_labels = test

    def objective(trial):
        scores = score_fn(trial, train_pairs)
        thr, acc = best_threshold_accuracy(scores, train_labels)
        trial.set_user_attr('threshold', thr)
        return acc

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction='maximize', sampler=sampler, study_name=study_name)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_trial.params
    best_thr = study.best_trial.user_attrs['threshold']

    # rebuild a "frozen" trial to recompute scores with best params on test set
    frozen = optuna.trial.FixedTrial(best_params)
    test_scores = score_fn(frozen, test_pairs)
    test_acc = accuracy_at_threshold(test_scores, test_labels, best_thr)

    return {
        'best_params': best_params,
        'threshold': best_thr,
        'train_accuracy': study.best_value,
        'test_accuracy': test_acc,
        'study': study,
    }


def tune_and_evaluate_discrete(predict_fn, train, test, n_trials=20, seed=0, study_name=None):
    """
    predict_fn(trial, pairs) -> boolean/0-1 array of predictions (no
    separate threshold step -- used for Mithril, whose discovery process
    IS the classifier).
    """
    train_pairs, train_labels = train
    test_pairs, test_labels = test

    def objective(trial):
        pred = predict_fn(trial, train_pairs)
        return accuracy_of_prediction(pred, train_labels)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction='maximize', sampler=sampler, study_name=study_name)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_trial.params
    frozen = optuna.trial.FixedTrial(best_params)
    test_pred = predict_fn(frozen, test_pairs)
    test_acc = accuracy_of_prediction(test_pred, test_labels)

    return {
        'best_params': best_params,
        'train_accuracy': study.best_value,
        'test_accuracy': test_acc,
        'study': study,
    }


def run_method_battery(seq, num_entities, positive_pairs, candidate_codes, counts,
                        neg_modes=('uniform', 'popularity'), n_trials=20, seed=0,
                        include_full_history=False, full_history_w=200,
                        full_history_min_count=1, full_history_kwargs=None,
                        full_history_cache=None,
                        pob_kwargs=None, pob_cache=None, tardis_d_choices=(4, 8, 16),
                        verbose=True):
    """
    Builds a labeled dataset (positives + negatives) per negative-sampling
    mode and runs every baseline + TARDIS on it, each with its own
    Optuna-tuned hyperparameters/threshold on a disjoint train/test split.

    full_history_cache: optional precomputed (pair_count, counts) tuple
    (e.g. from `build_cooccurrence`) to reuse across multiple calls (the
    table doesn't depend on which positive/negative pairs are evaluated,
    only on the trace) instead of recomputing per level. If not given, the
    pair table is capped at 2x the number of candidates by default -- the
    same fairness-matched budget as the AvgInterarrival/Bloom/Mithril blind
    pass (build_fair_baseline_stats), not an unbounded oracle.

    pob_cache: optional precomputed dict from `build_fair_baseline_stats`
    (the blind AvgInterarrival/Bloom/Mithril pass) to reuse across
    multiple calls -- like full_history_cache, it depends only on the
    trace and min_count, not on which pairs are evaluated, and is far too
    expensive (a full O(n*w) blind pass) to rebuild per level/neg_mode.

    Returns: dict[neg_mode][method_name] -> result dict (from
    tune_and_evaluate_*), plus 'n_positive'/'n_pairs' metadata.
    """
    pob_kwargs = pob_kwargs or {}
    results = {}

    if include_full_history and full_history_cache is None:
        fh_kwargs = dict(chunk_size=100_000, max_dict_size=2 * len(candidate_codes),
                          prune_min_keep=2)
        fh_kwargs.update(full_history_kwargs or {})
        t0 = time.time()
        pair_count, gt_counts, _ = build_cooccurrence(
            seq, min_count=full_history_min_count, w=full_history_w, verbose=False,
            **fh_kwargs)
        full_history_cache = (pair_count, gt_counts)
        if verbose:
            print(f'  [full history] built co-occurrence table in {time.time()-t0:.1f}s '
                  f'({len(pair_count):,} pairs, cap={fh_kwargs["max_dict_size"]:,})')

    if pob_cache is None:
        t0 = time.time()
        pob_build_kwargs = dict(min_count=5, w=pob_kwargs.get('w_bloom', 200),
                                 bloom_bits=pob_kwargs.get('bloom_bits', 256),
                                 bloom_k=pob_kwargs.get('bloom_k', 4),
                                 bloom_seed=pob_kwargs.get('bloom_seed', 17))
        pob_cache = build_fair_baseline_stats(seq, verbose=verbose, **pob_build_kwargs)
        if verbose:
            print(f'  [fair baselines] built blind pass in {time.time()-t0:.1f}s')

    for neg_mode in neg_modes:
        pairs, labels = build_labeled_dataset(
            positive_pairs, candidate_codes, counts, neg_mode=neg_mode, seed=seed)
        train, test = train_test_split(pairs, labels, test_frac=0.5, seed=seed + 1)
        if verbose:
            print(f'  [{neg_mode}] {len(positive_pairs)} positives, {len(pairs)} total pairs, '
                  f'train={len(train[1])} test={len(test[1])}')

        method_results = {'n_positive': len(positive_pairs), 'n_pairs': len(pairs)}

        # ---- TARDIS ----
        # NOTE: we tune beta (context speed) directly rather than lambda.
        # The paper's own Table 4 hyperparameter search on real traces
        # found optimal beta in the ~1e-7 to 1e-5 range (context that
        # decorrelates over hundreds of thousands of requests) -- a much
        # slower-moving context than a naive lambda~0.05 default implies
        # (beta = 1-exp(-2*lambda) ~= 0.1 at lambda=0.05). At multi-million
        # -event trace scale, a context that decorrelates in tens of
        # requests (beta ~ 1e-2) is far too fast to ever place two
        # occurrences of the same recurring pair under correlated context.
        def tardis_score_fn(trial, pairs_):
            d = trial.suggest_categorical('d', list(tardis_d_choices))
            alpha = trial.suggest_float('alpha', 0.02, 0.5, log=True)
            beta = trial.suggest_float('beta', 1e-7, 1e-2, log=True)
            sk = TardisSketch(num_entities=num_entities, d=d, alpha=alpha, beta=beta, seed=seed)
            sk.run_fast(seq, seed=seed)
            return sk.similarity_batch(pairs_[:, 0], pairs_[:, 1])

        t0 = time.time()
        method_results['TARDIS'] = tune_and_evaluate_continuous(
            tardis_score_fn, train, test, n_trials=n_trials, seed=seed,
            study_name=f'tardis_{neg_mode}')
        if verbose:
            print(f'    TARDIS: test_acc={method_results["TARDIS"]["test_accuracy"]:.3f} '
                  f'({time.time()-t0:.1f}s)')

        # ---- online pairwise baselines (interarrival, bloom, mithril) ----
        t0 = time.time()
        pob = PairwiseOnlineBaselines(seq, pairs, num_entities, precomputed=pob_cache, **pob_kwargs)
        if verbose:
            print(f'    [pairwise baselines lookup: {time.time()-t0:.1f}s]')

        all_interarrival = pob.interarrival_score()

        def interarrival_score_fn(trial, pairs_):
            return subset_scores(pob.pairs, all_interarrival, pairs_)

        method_results['AvgInterarrival'] = tune_and_evaluate_continuous(
            interarrival_score_fn, train, test, n_trials=1, seed=seed,
            study_name=f'interarrival_{neg_mode}')
        if verbose:
            print(f'    AvgInterarrival: test_acc={method_results["AvgInterarrival"]["test_accuracy"]:.3f}')

        all_bloom = pob.bloom_score()

        def bloom_score_fn(trial, pairs_):
            return subset_scores(pob.pairs, all_bloom, pairs_)

        method_results['Bloom'] = tune_and_evaluate_continuous(
            bloom_score_fn, train, test, n_trials=1, seed=seed,
            study_name=f'bloom_{neg_mode}')
        if verbose:
            print(f'    Bloom: test_acc={method_results["Bloom"]["test_accuracy"]:.3f}')

        def mithril_predict_fn(trial, pairs_):
            min_support = trial.suggest_int('min_support', 1, 20)
            min_conf = trial.suggest_float('min_confidence', 0.05, 0.95)
            pred_all = pob.mithril_predict(min_support=min_support, min_confidence=min_conf)
            return subset_scores(pob.pairs, pred_all.astype(float), pairs_)

        method_results['Mithril'] = tune_and_evaluate_discrete(
            mithril_predict_fn, train, test, n_trials=n_trials, seed=seed,
            study_name=f'mithril_{neg_mode}')
        if verbose:
            print(f'    Mithril: test_acc={method_results["Mithril"]["test_accuracy"]:.3f}')

        # ---- full history (Experiment 1 only) ----
        if include_full_history:
            pair_count, gt_counts = full_history_cache
            all_fh = transition_prob_score_from_cooccurrence(pair_count, pairs)

            def fh_score_fn(trial, pairs_):
                return subset_scores(pairs, all_fh, pairs_)

            method_results['FullHistory'] = tune_and_evaluate_continuous(
                fh_score_fn, train, test, n_trials=1, seed=seed,
                study_name=f'fullhistory_{neg_mode}')
            if verbose:
                print(f'    FullHistory: test_acc={method_results["FullHistory"]["test_accuracy"]:.3f}')

        results[neg_mode] = method_results

    return results
