#!/usr/bin/env bash
# Kick-the-tires check (~10 min incl. build and a 115 MB download).
# 1) Figure 9 pipeline on a 300k-request trace (~1 min)
# 2) build TARDIS-augmented libCacheSim, fetch one Wikipedia trace, simulate 2M requests (~5 min)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PYTHON:-python3}

echo "=== [1/2] Figure 9 smoke test ==="
cd "$ROOT/relationship-recovery"
$PY run_fig9.py --quick
test -s results_quick/fig9_results.json && test -s results_quick/fig9.pdf
echo "OK: relationship-recovery/results_quick/fig9.pdf"

echo "=== [2/2] Table 5 smoke test ==="
cd "$ROOT/cache-eviction"
[ -x libCacheSim/_build/bin/cachesim ] || ./setup_libcachesim.sh
$PY download_traces.py --traces cache-t-00
$PY run_table5.py --quick
test -s results_quick/table5.md
echo "OK: cache-eviction/results_quick/table5.md"
echo
echo "Getting-started checks passed."
