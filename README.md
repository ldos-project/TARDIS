# TARDIS: A Temporal Relationship Sketch for Online Systems Control (NSDI '27) — Artifact

This repository contains the artifact for the NSDI '27 paper *TARDIS: A Temporal Relationship
Sketch for Online Systems Control*. It reproduces two results of the paper:

| Paper result | What it shows | Directory | Full-run cost |
|---|---|---|---|
| **Figure 9** (§3.4) | TARDIS recovers latent Wikipedia-clickstream relationships more accurately (79–85%) than Full History, pairwise inter-arrival summaries, Bloom co-occurrence sketches and Mithril under the same state budget | [`fig9/`](fig9) | ~1 hour, 1 core, 16 GB RAM |
| **Table 5** (§6.2) | TARDIS-augmented eviction (LRUForgive, S3FIFOForgive) lowers the miss ratio of LRU and S3-FIFO across 8 cache workloads (159 traces in the paper) | [`table5/`](table5) | hours to a day on a many-core server, plus trace downloads (see below) |

The TARDIS sketch itself (Algorithm 1) is implemented twice: in Python
([`fig9/lib/tardis_sketch.py`](fig9/lib/tardis_sketch.py)) and in C++ inside our libCacheSim fork
([`LRUForgiveEmbCache.cpp`](https://github.com/Aryan470/libCacheSim/blob/embeddings/libCacheSim/cache/eviction/LRUForgiveEmbCache.cpp),
[`S3FIFOForgiveEmbCache.cpp`](https://github.com/Aryan470/libCacheSim/blob/embeddings/libCacheSim/cache/eviction/S3FIFOForgiveEmbCache.cpp)),
which also contains the forgiveness eviction rule (Algorithm 2). See [Code map](#code-map).

Badge-by-badge notes for the AEC are in [`docs/BADGES.md`](docs/BADGES.md).

---

## Requirements

* **OS**: Linux (tested on Ubuntu 20.04) or macOS (Figure 9 tested on macOS 15 / Apple Silicon).
  Table 5 needs Linux or macOS with a C/C++ toolchain.
* **Figure 9**: Python ≥ 3.9 and the packages in [`fig9/requirements.txt`](fig9/requirements.txt);
  16 GB RAM for the full run (peak ≈ 11 GB), 1 GB for the quick run.
* **Table 5**: `cmake` ≥ 3.12, a C++17 compiler, `glib-2.0` and `zstd` development headers, `wget`
  or `curl`, Python ≥ 3.8 (standard library, plus `optuna` for the tuning step). On Ubuntu: `table5/install_deps_ubuntu.sh`.
  On macOS: `brew install cmake glib zstd pkg-config`. Disk: see [Table 5](#table-5).

```bash
git clone <this repository> tardis-artifact && cd tardis-artifact
python3 -m venv .venv && source .venv/bin/activate
pip install -r fig9/requirements.txt
```

---

## Getting Started (≈ 10 minutes)

```bash
./scripts/getting_started.sh
```

This runs both pipelines end to end at small scale:

1. **Figure 9 smoke test** (`fig9/run_fig9.py --quick`, ≈ 1 min): builds the clickstream graph,
   generates a 300k-request trace, runs all five methods with 3 tuning trials each, and writes
   `fig9/results_quick/fig9.pdf`. The numbers are *not* comparable to the paper (shorter trace, smaller
   budget); the check is only that every method runs and the figure is produced.
2. **Table 5 smoke test** (≈ 5 min): builds the TARDIS-augmented libCacheSim
   (`table5/setup_libcachesim.sh`), downloads one Wikipedia CDN text trace (115 MB), and simulates
   the first 2M requests with LRU, LRUForgive, S3-FIFO and S3FIFOForgive
   (`table5/results_quick/table5.md`). For reference, on our machine this gives LRUForgive +6.4% over LRU.

The script ends with `Getting-started checks passed.`

---

## Detailed Instructions

### Figure 9

```bash
cd fig9
python3 run_fig9.py            # ≈ 1 hour, peak RSS ≈ 11 GB
```

Steps (all deterministic given `--seed 0`):

1. Load the Finnish Wikipedia clickstream dump for 2025-08 (bundled:
   `fig9/data/clickstream-fiwiki-2025-08.tsv.gz`, SHA-256 `efd0ca39…f8be`, CC0, from
   [dumps.wikimedia.org](https://dumps.wikimedia.org/other/clickstream/2025-08/)), keeping
   article→article links with ≥ 10 clicks: 124,521 articles, 249,931 edges.
2. Generate a 3M-request trace from 20 random-walk browsing sessions interleaved round-robin.
3. Reference pairs: (x, y) is related at level p if max(P<sub>xy</sub>, P<sub>yx</sub>) ≥ p, restricted to
   articles visited ≥ 5 times: **60,161 / 38,876 / 24,504** pairs for p = 0.3 / 0.5 / 1.0
   (the same counts as §3.4).
4. Build each baseline's online state in one pass over the trace, all with the same cap of
   10M retained pairs (co-occurrence window 200 requests).
5. For each p and each negative-sampling scheme, build a balanced 50/50 labeled set, tune every method
   with Optuna (TPE, 15 trials) on one half, and report accuracy on the held-out half.

Outputs in `fig9/results/`: `fig9_results.json` (accuracy table), `fig9.pdf`/`fig9.png`,
`fig9_raw.pkl` (best hyperparameters, thresholds, train/test accuracy), and a printed table.

**Expected result** ([`fig9/expected/`](fig9/expected): `fig9_results.json`, the paper's figure
`fig9_paper.pdf`, and the log of the paper's run `fig9_paper_run.log`): test accuracy (%).

| p | negatives | FullHistory | AvgInterarrival | Bloom | Mithril | **TARDIS** |
|---|---|---:|---:|---:|---:|---:|
| 0.3 | uniform | 71.8 | 71.8 | 49.8 | 71.8 | **79.0** |
| 0.3 | popularity | 71.6 | 71.4 | 49.8 | 71.2 | **79.0** |
| 0.5 | uniform | 72.8 | 72.8 | 50.0 | 72.8 | **82.6** |
| 0.5 | popularity | 72.7 | 72.3 | 50.0 | 72.1 | **82.7** |
| 1.0 | uniform | 71.7 | 71.7 | 49.9 | 71.7 | **84.6** |
| 1.0 | popularity | 71.6 | 71.4 | 49.9 | 71.0 | **84.3** |

The claim is that TARDIS has the highest accuracy at every level under both schemes (7–13 points
above the best baseline) and that its accuracy rises with p. The trace and reference pairs are
regenerated bit-for-bit; the paper's run used the "paper run" package versions in
`fig9/requirements.txt`. Other versions of Optuna or numba can change the tuned hyperparameters and
move individual numbers by about a point.

Re-plot any result file with `python3 plot_fig9.py <results.json> <out_stem>`.

### Table 5

Table 5 reports, per workload, the mean over that workload's evaluation traces of the per-trace
relative miss-ratio reduction `(mr_base − mr_forgive) / mr_base × 100`, at a cache size of 1% of
the trace's unique objects with object sizes ignored and a sketch budget of 5× the cache capacity.

```bash
cd table5
pip install -r requirements.txt                 # optuna, only needed for tuning
./setup_libcachesim.sh                          # clone + build our libCacheSim fork at the pinned commit
python3 download_traces.py --list               # what will be fetched
python3 download_traces.py                      # download + convert (resumable)
python3 tune_table5.py --threshold-only         # step 1: tune tau on the 'tune' traces -> params.json
python3 run_table5.py --jobs $(nproc)           # step 2: evaluate on the 'eval' traces (resumable)
python3 summarize_table5.py results/per_trace.csv
```

The procedure follows §6.1: for each workload, one third of the traces are used for Bayesian
optimization of the hyperparameters, and Table 5 reports the average over the remaining traces.

* **Traces** are listed in [`table5/traces/manifest.tsv`](table5/traces/manifest.tsv) (generated by
  `traces/build_manifest.py`): the 2019 Wikipedia CDN text/upload traces from Wikimedia, and the
  Meta CDN, Meta KV, Twitter, Tencent Photo, Tencent Block and Alibaba Block traces from the CMU
  libCacheSim trace repository. They are not redistributed here. Wikipedia traces are converted to
  libCacheSim's `oracleGeneral` format with `traceConv`; the others are already in that format.
  The paper drew random subsets of the Twitter (7), Tencent Block (50) and Alibaba Block (50)
  datasets and a random one-third tuning split; those draws were not recorded, so `build_manifest.py`
  repeats the same procedure with a fixed seed. Per-workload averages over a different random subset
  can therefore differ from Table 5, most for the high-variance block workloads (Figures 18–19).
  The CMU repository currently has 4 Meta KV traces (the paper used 5), so the manifest has 158 traces.
* **Hyperparameters** are in [`table5/params.json`](table5/params.json). α and λ are pre-filled from
  Table 8 of the paper; libCacheSim's `ctx-speed` parameter is derived from λ as
  `(1 − e^(−20λ)) / 10` because the C++ implementation advances the context once every 10 requests.
  The forgiveness threshold τ is not listed in the paper, so step 1 tunes it
  (`--threshold-only`, Optuna TPE, 30 trials by default is enough for one parameter). To redo the
  paper's full 3-parameter, 500-trial search instead, run `python3 tune_table5.py --n-trials 500`
  (same search space and seed as the original tuning scripts; expensive: 500 × #tuning-traces
  simulations per workload and policy; `--max-req` tunes on trace prefixes to cut cost).
* **Subsets**: every script takes `--workloads` (and `run_table5.py`/`download_traces.py` take
  `--traces`), so reviewers with limited time or disk can reproduce a subset, e.g. Wiki Text:
  `python3 download_traces.py --workloads wiki_text && python3 tune_table5.py --threshold-only --workloads wiki_text && python3 run_table5.py --workloads wiki_text`.
* **Cost**: each simulation is single-threaded; the augmented policies run at roughly 0.2–0.5 M
  requests/s, the baselines 3–8 M requests/s. Over all traces (≈ 16 billion requests) evaluation
  needs roughly 30–60 CPU-hours, i.e. a few hours on a 16–32-core server. Wiki Text alone
  (21 traces, 2.4 GB download) is a good first target: one of its traces takes under a minute per
  policy.
* **Disk**: the Wikipedia downloads are 2.4 GB (text) and 27 GB (upload) compressed and roughly
  double after conversion; with the CMU traces, plan for several hundred GB for the full set.

**Expected result**: [`table5/expected/table5_paper.csv`](table5/expected/table5_paper.csv).

| Workload | LRUForgive | S3FIFOForgive |
|---|---:|---:|
| Wiki Upload | +12.00 | +0.65 |
| Wiki Text | +9.93 | +0.87 |
| Meta KV | +7.77 | +0.87 |
| Tencent Photo | +0.60 | +0.00 |
| Tencent Block | +3.53 | +1.01 |
| Meta CDN | +2.94 | +0.63 |
| Alibaba Block | +2.71 | +0.81 |
| Twitter | +2.70 | +0.00 |

The simulator is deterministic (fixed seed 42): the same traces and parameters give identical miss
ratios. Because the trace subsets, split and threshold are re-derived (see above), individual
workload averages can differ from the table, most for the block and Twitter workloads. The claim is
that LRUForgive improves on LRU in every workload, with the largest gains on the CDN and Meta KV
workloads, and that S3FIFOForgive improves on S3-FIFO by a smaller margin in most workloads.
As a reference point, the single trace `cache-t-00` with the default threshold τ = 0.4 gives
LRUForgive +9.95% over LRU (paper's Wiki Text average: +9.93%).

---

## Code map

| Paper | Code |
|---|---|
| Algorithm 1 (sketch update), Table 2 interface | `fig9/lib/tardis_sketch.py`; C++: `LRUForgiveEmbCacheEmbeddingManager` in `LRUForgiveEmbCache.cpp` |
| Algorithm 2 (forgiveness eviction), LRUForgive | `libCacheSim/cache/eviction/LRUForgiveEmbCache.cpp` (algorithm name `LRUForgiveEmbCache`) |
| S3FIFOForgive | `libCacheSim/cache/eviction/S3FIFOForgiveEmbCache.cpp` (algorithm name `s3fifoforgive-embcache`) |
| §3.4 baselines (Full History, AvgInterarrival, Bloom, Mithril) | `fig9/lib/groundtruth.py`, `fig9/lib/baselines.py` |
| §3.4 trace generation and reference pairs | `fig9/lib/clickstream.py` |
| §3.4 tuning / evaluation protocol | `fig9/lib/eval_pipeline.py` |

Parameters of the C++ policies (passed with `cachesim … -e "k=v,…"`): `lr` (α), `ctx-speed` (context
step, see above), `threshold` (τ), `window` (recent-object FIFO length w, default 16), `max-forgives`
(B, default 5), `min-access` (accesses before an object gets a sketch, default 2), `max-emb-entries`
(sketch budget, e.g. `5x` = 5× cache capacity).

## Repository layout

```
fig9/                 Figure 9: run_fig9.py, plot_fig9.py, lib/, data/ (clickstream dump), expected/
table5/               Table 5: setup_libcachesim.sh, download_traces.py, tune_table5.py, run_table5.py,
                      summarize_table5.py, params.json, traces/{manifest.tsv,build_manifest.py},
                      patches/, expected/
scripts/              getting_started.sh
docs/BADGES.md        notes for the Available / Functional / Reproduced badges
```

## Notes

* The C++ build applies `table5/patches/0001-histogram-glib-compat.patch`, which replaces a `g_memdup2`
  call (glib ≥ 2.68 only) with an equivalent `malloc` + copy so that libCacheSim builds on Ubuntu 20.04.
  It does not touch any eviction policy.
* The VM-migration, load-balancing and Apache Traffic Server experiments (Figures 11–14, Table 6) need
  multi-node CloudLab testbeds and are not part of this artifact.

## Contact

Jiayi Chen (UT Austin) and Aryan Khatri (UT Austin).
