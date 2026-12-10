#!/usr/bin/env bash
# Downloads every raw source into data/raw/. Run from the repo root:  bash src/00_download.sh
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

# 1. DREAM 2024 Olfactory Mixtures challenge data (train + leaderboard pairs, mixture definitions, SMILES)
[ -d olfboost ] || git clone --depth 1 https://github.com/Satarifard/CWYK-Olfboost olfboost

# 2. openpom (single-molecule GS-LF dataset + model code)
[ -d openpom ] || git clone --depth 1 https://github.com/ARY2260/openpom openpom

# 3. Keller & Vosshall 2016 (per-subject ratings, two dilutions) from pyrfume-data, sparse checkout
if [ ! -d keller_2016 ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/pyrfume/pyrfume-data _pyrfume
  (cd _pyrfume && git sparse-checkout set keller_2016)
  mv _pyrfume/keller_2016 keller_2016 && rm -rf _pyrfume
fi
echo "Raw data ready in $(pwd)"
