# Notes for the Artifact Evaluation Committee

We apply for all three NSDI '27 badges. This page maps each badge's criteria to this artifact.

## Artifacts Available

* Source: this repository and our libCacheSim fork
  (<https://github.com/Aryan470/libCacheSim>, branch `embeddings`, commit
  `3f459ffbcbdb42f5218172f74bd08949f71b821e`, pinned in `table5/setup_libcachesim.sh`).
* Archival copy: <!-- TODO(authors): Zenodo DOI --> a Zenodo record holding a snapshot of this
  repository **and** of the libCacheSim fork at the pinned commit, so the artifact does not depend
  on either GitHub repository staying online.
* Data: the clickstream dump used by Figure 9 is bundled (CC0). The cache traces for Table 5 are
  public datasets (Wikimedia, CMU libCacheSim trace repository) and are fetched by
  `table5/download_traces.py` from the URLs in `table5/traces/manifest.tsv`.

## Artifacts Functional

| Criterion | Where |
|---|---|
| Documentation | `README.md`: requirements, getting-started, detailed per-result instructions, expected outputs, code map |
| Completeness | The TARDIS sketch (Algorithm 1) in Python and C++; the forgiveness eviction rule (Algorithm 2) for LRU and S3-FIFO; all four §3.4 baselines; the trace generator, reference-pair construction and tuning/evaluation protocol of §3.4; the Table 5 simulation, aggregation and hyperparameters |
| Exercisability | `scripts/getting_started.sh` exercises both pipelines in about 10 minutes; every result has a single entry-point script |

## Results Reproduced

| Claim in the paper | How to check | Expected |
|---|---|---|
| Fig. 9: TARDIS recovers clickstream relationships better than every baseline at every p, under both negative-sampling schemes | `cd fig9 && python3 run_fig9.py` (~1 hour, 16 GB RAM) | `fig9/expected/fig9_results.json`; TARDIS 79.0 / 82.6 / 84.6 % (uniform), 7–13 points above the best baseline |
| Table 5: LRUForgive reduces LRU's miss ratio in all 8 workloads, by up to 12% | `cd table5 && ./setup_libcachesim.sh && python3 download_traces.py && python3 tune_table5.py --threshold-only && python3 run_table5.py` | `table5/expected/table5_paper.csv` |
| Table 5: S3FIFOForgive reduces S3-FIFO's miss ratio in most workloads, by a smaller margin | same run | same file |

Table 5 caveat: the paper's random trace subsets (Twitter, Tencent Block, Alibaba Block), its
tuning/evaluation split and its tuned thresholds were not recorded. The artifact repeats the same
procedure with fixed seeds (`table5/traces/build_manifest.py`, `table5/tune_table5.py`), so the claims
above should hold but individual block-workload averages can differ from the paper.

Both pipelines are deterministic for fixed inputs (seed 0 for Figure 9, seed 42 inside the
simulator). Figure 9's trace and reference pairs are regenerated bit-for-bit; with Optuna/numba versions other
than the paper run's (listed in `fig9/requirements.txt`) individual cells can move by about a point.

If the full Table 5 run is too long for the evaluation window, a representative subset is
`--workloads wiki_text meta_cdn` (24 traces, about 0.5 billion requests).
