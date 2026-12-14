
# TARDIS

TARDIS is a temporal relationship sketch for online systems control. It compresses each entity's activity history into a short vector, so that the cosine similarity of two sketches recovers a recency-weighted measure of how closely their activity aligns in time, without keeping explicit pairwise state. Controllers use this similarity as an auxiliary signal alongside their existing state, for example to retain a cache eviction candidate that is closely related to recently accessed objects.

This repository provides the artifact for two results of our NSDI'27 paper `TARDIS: A Temporal Relationship Sketch for Online Systems Control`: the relationship-recovery comparison of Figure 9 (`relationship-recovery/`) and the TARDIS-augmented cache eviction results of Table 5 (`cache-eviction/`).

## Artifact Evaluation

1. **Clone the repository and install the Python dependencies:**
   ```bash
   git clone <repository-url> tardis-artifact
   cd tardis-artifact
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r relationship-recovery/requirements.txt -r cache-eviction/requirements.txt
   ```
   Table 5 also needs a C++ toolchain: on Ubuntu run `cache-eviction/install_deps_ubuntu.sh`; on macOS run `brew install cmake glib zstd pkg-config`.

2. **Getting started (about 10 minutes):**
   ```bash
   ./scripts/getting_started.sh
   ```
   This runs both pipelines at small scale: Figure 9 on a 300k-request trace, then a libCacheSim build and a 2M-request simulation of one Wikipedia trace. It ends with `Getting-started checks passed.`

3. **Choose the result to reproduce:**

   **Option A: Figure 9, relationship recovery**
   - See [`relationship-recovery/README.md`](relationship-recovery/README.md) for detailed instructions
   - Single machine, 1 core, 16 GB RAM, about 1 hour

   **Option B: Table 5, cache eviction**
   - See [`cache-eviction/README.md`](cache-eviction/README.md) for detailed instructions
   - Many-core Linux server recommended (30–60 CPU-hours for all workloads); supports per-workload subsets

## Expected Results

**Figure 9**: test accuracy (%) of recovering Wikipedia-clickstream relationships ([`relationship-recovery/expected/`](relationship-recovery/expected)).

| p | negatives | FullHistory | AvgInterarrival | Bloom | Mithril | **TARDIS** |
|---|---|---:|---:|---:|---:|---:|
| 0.3 | uniform | 71.8 | 71.8 | 49.8 | 71.8 | **79.0** |
| 0.3 | popularity | 71.6 | 71.4 | 49.8 | 71.2 | **79.0** |
| 0.5 | uniform | 72.8 | 72.8 | 50.0 | 72.8 | **82.6** |
| 0.5 | popularity | 72.7 | 72.3 | 50.0 | 72.1 | **82.7** |
| 1.0 | uniform | 71.7 | 71.7 | 49.9 | 71.7 | **84.6** |
| 1.0 | popularity | 71.6 | 71.4 | 49.9 | 71.0 | **84.3** |

**Table 5**: average relative miss-ratio reduction (%) over the base policy, at 1% cache size ([`cache-eviction/expected/`](cache-eviction/expected)).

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

## TARDIS Sketch

### Step 1: Define Entities, Clock and Update Trigger

An entity is the object whose activity history is compared (a cached object, a VM, a pod). The clock is the application-defined time used to advance the shared context: request count for caching, wall-clock time for VM migration and load balancing.

### Step 2: Maintain Sketches (Algorithm 1)

Python implementation: `relationship-recovery/lib/tardis_sketch.py`.

```python
from lib.tardis_sketch import TardisSketch

sk = TardisSketch(num_entities, d=8, alpha=0.2, beta=1e-5, seed=0)
for x in trace:          # integer entity ids
    sk.advance()         # S.advance(1): move the shared context one clock tick
    sk.update(x)         # S.update(x): pull x's sketch toward the current context
sk.similarity(a, b)      # S.similarity(a, b): cosine similarity
```
Arguments:
- `d` — Sketch dimension (8–16 suffices in practice).
- `alpha` — Learning rate α; each update keeps a factor √(1−α) of the old sketch.
- `beta` — Context step per clock tick, `beta = 1 − e^(−2λ)` for decay rate λ (alternatively pass `lam`).
- `seed` — Seed of the shared context process; sketches are comparable only under the same seed.

`TardisSketch.run_fast(seq)` is a numba-compiled version of the loop above for traces with millions of events.

### Step 3: Use Similarity in a Controller (Algorithm 2)

The cache eviction integration is implemented in C++ inside our libCacheSim fork ([Aryan470/libCacheSim, branch `embeddings`](https://github.com/Aryan470/libCacheSim/tree/embeddings)):
- `libCacheSim/cache/eviction/LRUForgiveEmbCache.cpp` — LRUForgive (cachesim algorithm `LRUForgiveEmbCache`)
- `libCacheSim/cache/eviction/S3FIFOForgiveEmbCache.cpp` — S3FIFOForgive (cachesim algorithm `s3fifoforgive-embcache`)

When the base policy picks a victim, its maximum sketch similarity to the last `window` accessed objects is compared with `threshold`. A victim above the threshold is forgiven (moved to the MRU position for LRU, to the head of the main FIFO for S3-FIFO), up to `max-forgives` times per eviction.

```
cachesim <trace> oracleGeneral LRUForgiveEmbCache 0.01 --ignore-obj-size=true -e "lr={},ctx-speed={},threshold={},max-emb-entries={}"
```
Arguments (passed with `-e`):
- `lr` — Sketch learning rate α.
- `ctx-speed` — Context step per request. The context is advanced once every 10 requests, so `ctx-speed = (1 − e^(−20λ)) / 10` for decay rate λ.
- `threshold` — Forgiveness similarity threshold τ (default 0.4).
- `window` — Length w of the recent-object FIFO (default 16).
- `max-forgives` — Forgiveness budget B per eviction (default 5).
- `min-access` — Accesses before an object gets a sketch (default 2).
- `max-emb-entries` — Sketch budget, as a count or a multiple of the cache capacity such as `5x` (default unlimited).

S3FIFOForgive additionally takes the S3-FIFO parameters `small-size-ratio`, `ghost-size-ratio` and `move-to-main-threshold`.

## Repository Layout

```
relationship-recovery/  Figure 9: run_fig9.py, plot_fig9.py, lib/ (sketch + baselines), data/, expected/
cache-eviction/         Table 5: setup_libcachesim.sh, download_traces.py, tune_table5.py, run_table5.py,
                        summarize_table5.py, params.json, traces/, patches/, expected/
scripts/                getting_started.sh
```

The VM migration, request load balancing and Apache Traffic Server experiments (Figures 11–14, Table 6) need multi-node CloudLab testbeds and are not part of this artifact.
