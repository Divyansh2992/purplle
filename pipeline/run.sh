#!/usr/bin/env bash
# One command to process all clips → events, then import POS data
# Usage: ./run.sh <clips_dir> <layout_json> <output_events_jsonl> [pos_csv_glob]
# Example: ./run.sh ../data/clips ../data/store_layout.json ../data/events.jsonl "../data/*.csv"

set -e

CLIPS_DIR="${1:-../data/clips}"
LAYOUT="${2:-../data/store_layout.json}"
OUTPUT="${3:-../data/events.jsonl}"
POS_CSV="${4:-../data/*.csv}"
REID_STORE="${5:-../data/reid_store.pkl}"

> "$OUTPUT"   # truncate

# Fresh Re-ID store for each run so cross-camera matching starts clean
rm -f "$REID_STORE"
echo "✓ Re-ID store reset: $REID_STORE"

echo "Processing all clips in $CLIPS_DIR"
echo "Layout: $LAYOUT"
echo "Output: $OUTPUT"
echo ""

found_clips=0
for store_dir in "$CLIPS_DIR"/*/; do
    store_id=$(basename "$store_dir")
    for clip in "$store_dir"*.mp4 "$store_dir"*.avi "$store_dir"*.mov; do
        [ -f "$clip" ] || continue
        found_clips=$((found_clips + 1))
        filename=$(basename "$clip")
        camera_id="${filename%.*}"
        clip_start_ts="2026-04-10T10:00:00Z"

        echo "→ $store_id / $camera_id"
        python3 detect.py "$clip" \
            --store-id "$store_id" \
            --camera-id "$camera_id" \
            --layout "$LAYOUT" \
            --output "$OUTPUT" \
            --clip-start-ts "$clip_start_ts" \
            --reid-store "$REID_STORE"
    done
done

if [ "$found_clips" -eq 0 ]; then
    echo "⚠️  No video clips found in $CLIPS_DIR"
    echo "   Expected structure: $CLIPS_DIR/<STORE_ID>/CAM_ENTRY_01.mp4"
    exit 0
fi

echo ""
echo "✓ All clips processed. Events at: $OUTPUT"
echo "  Total events: $(wc -l < "$OUTPUT")"
echo "  Unique visitors (cross-cam): $(python3 -c "
import pickle, sys
try:
    d = pickle.load(open('$REID_STORE','rb'))
    ids = {r.visitor_id for r in d.get('records',[])}
    print(len(ids))
except: print('N/A')
")"

# Import POS data and correlate with visitor events
echo ""
echo "Importing POS data..."
python3 import_pos.py \
    --csv "$POS_CSV" \
    --events "$OUTPUT" \
    --output "../data/pos_transactions.jsonl"
