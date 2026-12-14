
# Figure 9: Recovering Latent Relationships

This experiment (§3.4 of the paper) asks how well TARDIS and four alternative online representations recover latent relationships from an interleaved request stream. The relationships come from real browsing behavior (Wikipedia clickstream), and every method only sees the generated request stream.

Requirements: Python ≥ 3.9, `pip install -r requirements.txt`, 16 GB RAM (peak ≈ 11 GB), about 1 hour on one core.

### Step 1: Smoke Test

```sh
python run_fig9.py --quick
```
Runs the whole pipeline on a 300k-request trace with a 1M-pair budget and 3 tuning trials (about 1 minute). The output in `results_quick/` checks that every method runs; its numbers are not comparable to the paper.

---

### Step 2: Reproduce Figure 9

```sh
python run_fig9.py
```
The script runs five stages, all deterministic for a fixed seed:

1. **Clickstream graph.** Loads the Finnish Wikipedia clickstream dump for 2025-08 (bundled as `data/clickstream-fiwiki-2025-08.tsv.gz`, CC0, from [dumps.wikimedia.org](https://dumps.wikimedia.org/other/clickstream/2025-08/)) and keeps article→article links with ≥ 10 clicks: 124,521 articles, 249,931 edges.
2. **Trace.** Generates a 3M-request trace from 20 random-walk browsing sessions interleaved round-robin.
3. **Reference pairs.** Pair (x, y) is related at level p if max(P<sub>xy</sub>, P<sub>yx</sub>) ≥ p, restricted to articles visited ≥ 5 times. This gives 60,161 / 38,876 / 24,504 pairs for p = 0.3 / 0.5 / 1.0.
4. **Baseline state.** Builds the state of Full History, AvgInterarrival, Bloom and Mithril in one pass over the trace, all capped at the same number of retained pairs.
5. **Tune and evaluate.** For each p and each negative-sampling scheme (uniform or popularity-weighted), builds a balanced 50/50 labeled set, tunes every method with Optuna (TPE) on one half, and reports accuracy on the held-out half.

Arguments:
- `--n-requests` — Trace length (default 3,000,000).
- `--n-sessions` — Number of interleaved browsing sessions (default 20).
- `--window` — Co-occurrence window of the baselines, in requests (default 200).
- `--pair-cap` — Maximum number of pairs retained by the pairwise baselines (default 10,000,000).
- `--chunk-size` — Requests processed between pruning checks (default 10,000).
- `--n-trials` — Optuna trials per tuned method (default 15).
- `--seed` — Seed for trace generation, negative sampling and tuning (default 0).
- `--clickstream` — Path to a clickstream dump (default: the bundled one).
- `--out` — Output directory (default `results/`).
- `--quick` — Smoke-test settings (see Step 1).

Outputs in `results/`:
- `fig9_results.json` — Test accuracy (%) per level, sampling scheme and method.
- `fig9.pdf`, `fig9.png` — The figure.
- `fig9_raw.pkl` — Tuned hyperparameters, decision thresholds and train/test accuracy of every method.

---

### Step 3: Compare with the Paper

`expected/` holds the paper's run: `fig9_results.json`, the figure `fig9_paper.pdf` and the run log `fig9_paper_run.log`. Plot any result file with:
```sh
python plot_fig9.py expected/fig9_results.json /tmp/fig9_expected
```

The claim is that TARDIS has the highest accuracy at every level under both sampling schemes (7–13 points above the best baseline) and that its accuracy rises with p. The trace and reference pairs regenerate bit-for-bit. The paper's run used the package versions listed in `requirements.txt`; with other Optuna or numba versions the tuned hyperparameters can differ and individual numbers can move by about a point.

## Code

- `lib/tardis_sketch.py` — TARDIS sketch (Algorithm 1).
- `lib/clickstream.py` — Clickstream graph, session trace generator and reference pairs.
- `lib/groundtruth.py` — Windowed co-occurrence table (Full History baseline).
- `lib/baselines.py` — AvgInterarrival, Bloom co-occurrence and Mithril baselines.
- `lib/eval_pipeline.py` — Negative sampling, train/test split and Optuna tuning.
- `lib/plotting.py` — Figure style.
