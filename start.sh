#!/usr/bin/env bash
# ============================================================
# Store Intelligence — One-command startup
#
# Just run:  bash start.sh
#
# What happens automatically:
#   1. API starts on http://localhost:8000
#   2. Dashboard starts on http://localhost:8001
#   3. Watcher scans videos/ and data/
#      → detects all video files + CSV + store map
#      → runs YOLO detection on every camera
#      → classifies cameras via Gemini (if new store map)
#      → imports POS data
#      → ingests everything into the API
#      → dashboard shows live data
#
# To update with new recordings:
#   - Drop new .mp4 files into videos/    → pipeline reruns automatically
#   - Drop new .csv into data/            → POS data updates automatically
#   - Drop new store map .png into data/  → cameras are re-classified
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/.venv/bin/python3"

# Load .env file
ENV_FILE="$SCRIPT_DIR/.env"
if [ -f "$ENV_FILE" ]; then
    echo "→ Loading config from .env"
    # Export all non-comment, non-empty lines
    set -o allexport
    source "$ENV_FILE"
    set +o allexport
else
    echo "⚠  No .env file found — using environment variables"
fi

echo ""
echo "╔════════════════════════════════════════╗"
echo "║   ⚡ Store Intelligence — Starting     ║"
echo "╚════════════════════════════════════════╝"
echo ""

# ── Step 1: Kill any existing processes ──────────────────────
echo "→ Cleaning up old processes..."
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
lsof -ti:8001 | xargs kill -9 2>/dev/null || true
sleep 1

# ── Step 2: Always reset DB — events.jsonl is the source of truth ────
DB="$SCRIPT_DIR/app/store_intelligence.db"
rm -f "$DB" && echo "→ DB reset (events.jsonl is source of truth)"

# ── Step 3: Start API ─────────────────────────────────────────
echo "→ Starting API on http://localhost:8000 ..."
cd "$SCRIPT_DIR/app"
DATABASE_URL="sqlite+aiosqlite:///./store_intelligence.db" \
POS_FILE="../data/pos_transactions.jsonl" \
"$VENV" -m uvicorn main:app --host 0.0.0.0 --port 8000 \
  >> "$SCRIPT_DIR/logs/api.log" 2>&1 &
API_PID=$!

# Wait for API to be ready
echo -n "   Waiting for API"
for i in $(seq 1 20); do
    sleep 1
    if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
        echo " ✓"
        break
    fi
    echo -n "."
done

# ── Step 4: Start web dashboard ───────────────────────────────
echo "→ Starting dashboard on http://localhost:8001 ..."
mkdir -p "$SCRIPT_DIR/logs"
cd "$SCRIPT_DIR"
"$VENV" dashboard/web_dashboard.py \
  --api   http://localhost:8000 \
  --store "$STORE_ID_DETECTED" \
  --port  8001 \
  >> "$SCRIPT_DIR/logs/dashboard.log" 2>&1 &
DASH_PID=$!
sleep 1

# ── Step 5: Start auto-pipeline watcher (foreground) ─────────
echo "→ Starting auto-pipeline watcher..."
echo ""
echo "╔════════════════════════════════════════╗"
echo "║  Dashboard:  http://localhost:8001     ║"
echo "║  API docs:   http://localhost:8000/docs║"
echo "║                                        ║"
echo "║  Drop videos  → videos/               ║"
echo "║  Drop CSV     → data/                 ║"
echo "║  Drop map     → data/ (*.png)         ║"
echo "║  Everything updates automatically!    ║"
echo "╚════════════════════════════════════════╝"
echo ""
echo "Press Ctrl+C to stop everything."
echo ""

cd "$SCRIPT_DIR/pipeline"

# Trap Ctrl+C to kill all background processes
trap "echo ''; echo 'Stopping all services...'; kill $API_PID $DASH_PID 2>/dev/null; exit 0" INT TERM

# Always pass absolute paths so watcher works regardless of working directory
VIDEOS_ABS="$SCRIPT_DIR/videos"
DATA_ABS="$SCRIPT_DIR/data"
API_URL="http://localhost:${API_PORT:-8000}"

"$VENV" watcher.py \
  --videos "$VIDEOS_ABS" \
  --data   "$DATA_ABS" \
  --api    "$API_URL"
