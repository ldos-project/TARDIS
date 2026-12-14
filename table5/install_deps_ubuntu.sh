#!/usr/bin/env bash
# System packages needed to build libCacheSim and run the Table 5 scripts (Ubuntu 20.04/22.04/24.04).
set -euo pipefail
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libglib2.0-dev libzstd-dev zstd \
  python3 python3-pip git wget
