#!/usr/bin/env bash
# Run the whole pipeline on the flights selected in config.yaml.
# Usage: ./run_pipeline.sh            (everything)
#        ./run_pipeline.sh --no-train (reuse existing weights)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

$PY scripts/download_flights.py
$PY -m pipeline.s1a_parse_csv
$PY -m pipeline.s1b_index_frames
$PY -m pipeline.s3_make_labels      # stage 2 reads the boxes from stage 3, so 3 runs first
$PY -m pipeline.s2_eda
[[ "${1:-}" == "--no-train" ]] || $PY train/train_yolo.py
$PY -m pipeline.s5_batch_inference
$PY -m pipeline.s5b_depth_join
$PY -m pipeline.s6_analytics
echo "Done. Dashboard: .venv/bin/streamlit run dashboard/app.py"
