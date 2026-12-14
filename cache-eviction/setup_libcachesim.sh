#!/usr/bin/env bash
# Fetch and build the TARDIS-augmented libCacheSim (LRUForgiveEmbCache, S3FIFOForgiveEmbCache).
# Result: cache-eviction/libCacheSim/_build/bin/cachesim
set -euo pipefail
cd "$(dirname "$0")"

REPO=${LIBCACHESIM_REPO:-https://github.com/Aryan470/libCacheSim.git}
BRANCH=embeddings
COMMIT=3f459ffbcbdb42f5218172f74bd08949f71b821e   # commit used for the paper's cache results; override with LIBCACHESIM_COMMIT
COMMIT=${LIBCACHESIM_COMMIT:-$COMMIT}

if [ ! -d libCacheSim/.git ]; then
  git clone --branch "$BRANCH" "$REPO" libCacheSim
fi
git -C libCacheSim fetch --quiet origin "$BRANCH" || true
git -C libCacheSim checkout --quiet "$COMMIT"
echo "libCacheSim at $(git -C libCacheSim rev-parse --short HEAD)"

# glib < 2.68 (e.g. Ubuntu 20.04) has no g_memdup2; this patch is behavior-identical
# and only touches an unrelated histogram helper. Skipped if already applied.
if git -C libCacheSim apply --check ../patches/0001-histogram-glib-compat.patch 2>/dev/null; then
  git -C libCacheSim apply ../patches/0001-histogram-glib-compat.patch
  echo "applied patches/0001-histogram-glib-compat.patch"
fi

cmake -S libCacheSim -B libCacheSim/_build -DCMAKE_BUILD_TYPE=Release
cmake --build libCacheSim/_build -j"$( (command -v nproc >/dev/null && nproc) || sysctl -n hw.ncpu)" --target cachesim traceConv

./libCacheSim/_build/bin/cachesim 2>&1 | head -3 || true
echo "OK: $(pwd)/libCacheSim/_build/bin/cachesim"
