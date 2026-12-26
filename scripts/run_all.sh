#!/usr/bin/env bash
# Run DH-TTI inference and evaluation for the four frozen TSFMs.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../src"
PY="${PYTHON:-python}"
MODELS=(chronos2 timesfm25 boltbase sundial)
for m in "${MODELS[@]}"; do
  $PY run_main.py --model "$m"
  $PY run_stress.py --model "$m"
  $PY run_sweep.py --model "$m"
  $PY run_dense.py --model "$m"
  $PY run_external.py --model "$m"
  $PY run_latency.py --model "$m"
done
$PY eval_main_4.py
$PY eval_rest_4.py
$PY eval_sweep_4models.py
$PY eval_dense_4models.py
$PY eval_external_4.py
$PY eval_aq_clean_target.py
$PY summarize_latency.py chronos2,timesfm25,boltbase,sundial table5_latency_4models.csv
