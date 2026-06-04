#!/usr/bin/env bash
# Run full detection pipeline for any Brigade-format dataset.
# Works automatically with any new recording — timestamps auto-detected from OSD,
# CSV auto-discovered from the data folder, store_id read from store_layout.json.
#
# Usage: cd pipeline && bash run_brigade.sh [videos_dir] [data_dir] [output_file]

set -e

VENV="../.venv/bin/python3"
VIDEOS="${1:-../videos}"
DATA="${2:-../data}"
OUTPUT="${3:-$DATA/events.jsonl}"
LAYOUT="$DATA/store_layout.json"

echo "======================================"
echo " Store Intelligence — Detection Pipeline"
echo "======================================"
echo "Videos:  $VIDEOS"
echo "Data:    $DATA"
echo "Output:  $OUTPUT"
echo ""

# Run detection on all cameras — timestamps auto-detected from OSD
$VENV analyse_cameras.py \
  --videos "$VIDEOS" \
  --layout "$LAYOUT" \
  --output "$OUTPUT" \
  --data   "$DATA"

echo ""
echo "=== Importing POS data (auto-discovers CSV in $DATA) ==="
$VENV import_pos.py \
  --events "$OUTPUT" \
  --output "$DATA/pos_transactions.jsonl"

echo ""
echo "======================================"
echo " Done!"
echo " Events:  $OUTPUT ($(wc -l < "$OUTPUT") lines)"
echo " POS:     $DATA/pos_transactions.jsonl"
echo ""
echo " Next: start the API"
echo "   cd ../app"
echo "   DATABASE_URL='sqlite+aiosqlite:///./store_intelligence.db' ../.venv/bin/python3 -m uvicorn main:app --host 0.0.0.0 --port 8000"
echo "======================================"
