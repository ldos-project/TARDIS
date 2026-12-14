
# Table 5: TARDIS-Augmented Cache Eviction

This experiment (§6.2 of the paper) compares LRUForgive with LRU and S3FIFOForgive with S3-FIFO across 8 cache workloads. Each policy is simulated in libCacheSim with a cache size of 1% of the trace's unique objects and object sizes ignored. Table 5 reports, for each workload, the mean over its evaluation traces of the relative miss-ratio reduction `(mr_base − mr_forgive) / mr_base × 100`.

Requirements: Linux or macOS, `cmake` ≥ 3.12, a C++17 compiler, glib-2.0 and zstd headers (`install_deps_ubuntu.sh` on Ubuntu, `brew install cmake glib zstd pkg-config` on macOS), Python ≥ 3.8 with `pip install -r requirements.txt`.

### Step 1: Build libCacheSim

```sh
./setup_libcachesim.sh
```
Clones our libCacheSim fork ([Aryan470/libCacheSim](https://github.com/Aryan470/libCacheSim), branch `embeddings`) at the commit used for the paper and builds `cachesim` and `traceConv` into `libCacheSim/_build/bin/`. The script applies `patches/0001-histogram-glib-compat.patch` so that the build also works with glib < 2.68 (e.g. Ubuntu 20.04). The patch replaces a `g_memdup2` call in a histogram helper with an equivalent `malloc` and copy, and does not touch any eviction policy. Set `LIBCACHESIM_REPO` or `LIBCACHESIM_COMMIT` to override the source.

---

### Step 2: Download Traces

```sh
python3 download_traces.py --list
python3 download_traces.py
```
Downloads the traces listed in `traces/manifest.tsv` into `traces/data/<workload>/`. The 2019 Wikipedia CDN traces come from Wikimedia and are converted to libCacheSim's `oracleGeneral` format with `traceConv`. The Meta CDN, Meta KV, Twitter, Tencent Photo, Tencent Block and Alibaba Block traces come from the CMU libCacheSim trace repository and are already in that format. Files already present are skipped, so the script can be rerun after an interruption.

Arguments:
- `--workloads` — Only these workloads (e.g. `wiki_text meta_cdn`).
- `--traces` — Only these traces (e.g. `cache-t-00`).
- `--list` — Show which traces are present or missing without downloading.
- `--keep-raw` — Keep the downloaded `.gz` of Wikipedia traces after conversion.

Disk: the Wikipedia downloads are 2.4 GB (text) and 27 GB (upload) compressed, roughly double after conversion. With the CMU traces, plan for several hundred GB for the full set.

**Trace selection.** `traces/build_manifest.py` generates the manifest. The paper drew random subsets of the Twitter (7), Tencent Block (50) and Alibaba Block (50) datasets and assigned a random third of each workload's traces to tuning. Those draws were not recorded, so the script repeats the same procedure with a fixed seed. The CMU repository currently has 4 Meta KV traces (the paper used 5), so the manifest has 158 traces.

---

### Step 3: Tune Hyperparameters

```sh
python3 tune_table5.py --threshold-only
```
`params.json` holds the per-workload hyperparameters. α and λ are pre-filled from Table 8 of the paper; libCacheSim's `ctx-speed` is derived from λ as `(1 − e^(−20λ)) / 10`. The paper does not list the forgiveness threshold τ, so this step tunes it on each workload's `tune` traces and writes it back to `params.json`.

The script follows the paper's tuning procedure: Optuna TPE (seed 42), maximizing the mean relative miss-ratio reduction over the tuning traces, over the search space `lr` ∈ [0.01, 0.5] (log), `ctx_speed` ∈ [1e-7, 1e-3] (log), `threshold` ∈ [0.3, 0.95]. To rerun the paper's full 500-trial search over all three parameters:
```sh
python3 tune_table5.py --n-trials 500
```

Arguments:
- `--threshold-only` — Keep `lr` and `ctx_speed` from `params.json` and search only the threshold.
- `--n-trials` — Optuna trials per workload and policy (default 500, or 30 with `--threshold-only`).
- `--workloads` — Only these workloads.
- `--policies` — `LRUForgive` and/or `S3FIFOForgive` (default both).
- `--n-parallel-trials` — Trials evaluated concurrently (default 4).
- `--jobs-per-trial` — Simulations run concurrently within a trial (default 4).
- `--max-req` — Tune on the first N requests of each trace, to reduce cost.
- `--params` — Parameter file to read and update (default `params.json`).
- `--dry-run` — Print the best parameters without updating the file.

---

### Step 4: Evaluate

```sh
python3 run_table5.py --jobs $(nproc)
```
Runs `lru`, `LRUForgiveEmbCache`, `s3fifo` and `s3fifoforgive-embcache` on every downloaded `eval` trace and appends each miss ratio to `results/per_trace.csv`. Completed simulations are skipped on rerun. The script then prints Table 5 next to the paper's values and writes `results/table5.csv` and `results/table5.md`.

Arguments:
- `--jobs` — Parallel simulations (default: number of cores). Each simulation is single-threaded.
- `--workloads`, `--traces` — Only these workloads or traces.
- `--split` — Manifest split to evaluate: `eval` (default), `tune` or `all`.
- `--policies` — `LRUForgive` and/or `S3FIFOForgive` (default both).
- `--params` — Parameter file (default `params.json`).
- `--max-req` — Truncate every trace (testing only; use a separate `--out`).
- `--timeout` — Per-simulation timeout in seconds (default 6 hours).
- `--out` — Output directory (default `results/`).
- `--quick` — Smoke test: the first 2M requests of `cache-t-00`.

To regenerate the table from an existing result file:
```sh
python3 summarize_table5.py results/per_trace.csv
```

Cost: the augmented policies simulate roughly 0.2–0.5 M requests/s and the base policies 3–8 M requests/s. Evaluating all traces (≈ 16 billion requests) takes roughly 30–60 CPU-hours. A single Wikipedia trace takes under a minute per policy, so Wiki Text is a good first workload:
```sh
python3 download_traces.py --workloads wiki_text
python3 tune_table5.py --threshold-only --workloads wiki_text
python3 run_table5.py --workloads wiki_text
```

---

### Step 5: Compare with the Paper

`expected/table5_paper.csv` holds Table 5 as published. The simulator is deterministic: the same traces and parameters give identical miss ratios. Because the trace subsets, split and threshold are re-derived here, individual workload averages can differ from the paper, most for the block and Twitter workloads. The claim is that LRUForgive improves on LRU in every workload, with the largest gains on the CDN and Meta KV workloads, and that S3FIFOForgive improves on S3-FIFO by a smaller margin in most workloads. As a reference point, the single trace `cache-t-00` with the default threshold τ = 0.4 gives LRUForgive +9.95% over LRU (the paper's Wiki Text average is +9.93%).
