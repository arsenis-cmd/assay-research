#!/usr/bin/env bash
# Reproduce the "works on real data" numbers: 5 seeds -> mean [min-max].
#
# Prereqs:
#   pip install -r requirements.txt
#   export ASSAY_DATA_DIR=/path/to/dir   # must contain locomo10.json (LOCOMO is not redistributed; see README)
# Models (all-MiniLM-L6-v2, bart-large-mnli) download from Hugging Face on first run, then cache.
#
# Each seed ~5-6 min on CPU (the NLI passes dominate); 5 seeds ~30 min.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASSAY_DATA_DIR:?set ASSAY_DATA_DIR to a directory containing locomo10.json (see README.md)}"
CAP="${CAP:-1200}"
SEEDS="${SEEDS:-0 1 2 3 4}"

for s in $SEEDS; do
  echo "=== seed $s (cap $CAP) ==="
  python3 run_eval.py --corpus locomo --seed "$s" --cap "$CAP"
  cp results/real_locomo.json "results/seed_$s.json"
done

python3 aggregate.py
