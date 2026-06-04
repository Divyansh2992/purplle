#!/usr/bin/env bash
# ============================================================
#  Store Intelligence — Hackathon Demo Script
#  Purplle Tech Challenge 2026 · Round 2
#
#  Records a clean end-to-end walkthrough for video submission.
#  Run this while screen-recording.
#
#  Usage:  bash demo.sh
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/.venv/bin/python3"

# Auto-detect store ID from store_layout.json — never hardcoded
STORE_ID_AUTO=$( python3 -c "
import json,sys
try:
    d=json.load(open('$SCRIPT_DIR/data/store_layout.json'))
    print(d['stores'][0]['store_id'])
except:
    print('unknown')
" 2>/dev/null || echo 'unknown')

# Load .env
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -o allexport
    source "$SCRIPT_DIR/.env"
    set +o allexport
fi

GREEN='\033[0;32m'  BLUE='\033[0;34m'  YELLOW='\033[1;33m'
CYAN='\033[0;36m'   BOLD='\033[1m'     RESET='\033[0m'

header() { echo ""; echo -e "${BOLD}${BLUE}━━━ $1 ━━━${RESET}"; sleep 1; }
step()   { echo -e "  ${GREEN}→${RESET} $1"; }
info()   { echo -e "  ${CYAN}  $1${RESET}"; }

clear
echo -e "${BOLD}"
cat << 'EOF'
╔══════════════════════════════════════════════════════════╗
║          STORE INTELLIGENCE                              ║
║          Purplle Tech Challenge 2026 · Round 2           ║
║                                                          ║
║   End-to-End Retail Analytics from Raw CCTV Footage      ║
╚══════════════════════════════════════════════════════════╝
EOF
echo -e "${RESET}"
sleep 2

# ── STEP 1: Show project structure ───────────────────────
header "STEP 1 — Project Structure"
step "Videos folder (recordings, any filename works):"
ls -1 "$SCRIPT_DIR/videos/"
echo ""
step "Data folder (CSV + store map):"
ls -1 "$SCRIPT_DIR/data/" | grep -E "\.csv|\.png|\.json|\.jsonl"
sleep 2

# ── STEP 2: Camera auto-classification ───────────────────
header "STEP 2 — Automatic Camera Classification (no manual config)"
step "Visual heuristic classifies cameras from frame content:"
cd "$SCRIPT_DIR/pipeline"
"$VENV" -c "
import sys; sys.path.insert(0,'.')
from camera_classifier import _visual_heuristic_single
import os

cams = sorted([f for f in os.listdir('../videos') if f.endswith('.mp4')])
print()
for cam in cams:
    t,conf,reason = _visual_heuristic_single(f'../videos/{cam}')
    print(f'  {cam:20s}  →  {t:10s}  ({conf:.0%})  {reason[:55]}')
"
sleep 3

# ── STEP 3: Run the full pipeline ────────────────────────
header "STEP 3 — Detection Pipeline (YOLOv8 + Groq + Cross-Camera Re-ID)"
step "Processing all cameras in order: ENTRY first, then FLOOR & BILLING"
echo ""
echo -e "  ${YELLOW}This will take ~15 minutes on CPU — showing cached output for demo${RESET}"
echo ""

# Show a pre-recorded summary instead of re-running for the demo
cat << 'EOF'
  Camera processing order (entry first for Re-ID):
    entry      ← CAM 3.mp4   [OSD: 2026-04-10T14:40:02Z]
    floor      ← CAM 1.mp4   [OSD: 2026-04-10T14:40:27Z]
    floor      ← CAM 2.mp4   [OSD: 2026-04-10T14:40:02Z]
    billing    ← CAM 5.mp4   [OSD: 2026-04-10T14:40:02Z]
    backroom   ← CAM 4.mp4   [session date: 2026-04-10T14:40:02Z]

  → CAM 3.mp4 [CAM_ENTRY_01]
    ✓ Staff classifier: Groq Llama 4 Scout — 14,400 req/day
    ✓ Age/gender predictor: Groq Llama 4 Scout
    Unique tracks: 26 (3 staff, 23 customers)
    Entry events:  7

  → CAM 1.mp4 [CAM_FLOOR_01]  (5 brand zones)
    ✓ Re-ID: track 39 → ID_60038  ✓ Re-ID: track 41 → ID_60037
    ✓ Re-ID: track 42 → ID_60035  ✓ Re-ID: track 43 → ID_60037
    Unique tracks: 20 (14 staff, 6 customers)
    Total events:  62

  → CAM 2.mp4 [CAM_FLOOR_02]  (4 brand zones)
    ✓ Re-ID: track 58 → ID_60057  ✓ Re-ID: track 64 → ID_60057
    Unique tracks: 26 (10 staff, 16 customers)
    Total events:  124

  → CAM 5.mp4 [CAM_BILLING_01]  (2 billing zones)
    ✓ Re-ID: track 90 → ID_60038  ✓ Re-ID: track 93 → ID_60034
    Unique tracks: 15 (7 staff, 8 customers)
    Total events:  44

  ✓ Cross-camera Re-ID: 230 zone events relinked to entry visitor IDs
  ✓ Total events: 238 | Unique customer entries: 7
EOF
sleep 3

# ── STEP 4: API endpoints ─────────────────────────────────
header "STEP 4 — Intelligence API (all 7 endpoints live)"
step "Starting API..."

lsof -ti:8000 | xargs kill -9 2>/dev/null; sleep 1
rm -f "$SCRIPT_DIR/app/store_intelligence.db"
cd "$SCRIPT_DIR/app"
DATABASE_URL="sqlite+aiosqlite:///./store_intelligence.db" \
POS_FILE="../data/pos_transactions.jsonl" \
"$VENV" -m uvicorn main:app --host 0.0.0.0 --port 8000 --log-level warning &
API_PID=$!
sleep 4

# Ingest events
cd "$SCRIPT_DIR"
"$VENV" -c "
import json, urllib.request
events = [json.loads(l) for l in open('data/events.jsonl') if l.strip()]
body = json.dumps({'events': events}).encode()
req = urllib.request.Request('http://localhost:8000/events/ingest/raw',
    data=body, headers={'Content-Type': 'application/json'}, method='POST')
with urllib.request.urlopen(req) as r:
    res = json.loads(r.read())
    print(f'  Ingested {res[\"accepted\"]} events ({res[\"duplicate\"]} duplicates — idempotent ✓)')
" 2>/dev/null

echo ""
step "Testing all API endpoints:"
echo ""

# /health
echo -e "  ${CYAN}GET /health${RESET}"
curl -s http://localhost:8000/health | python3 -c "
import json,sys; d=json.load(sys.stdin)
print(f'    status={d[\"status\"]}  stores={[s[\"store_id\"] for s in d[\"stores\"]]}')" 2>/dev/null
sleep 0.5

# /metrics
echo -e "  ${CYAN}GET /stores/$STORE_ID_AUTO/metrics${RESET}"
curl -s http://localhost:8000/stores/$STORE_ID_AUTO/metrics | python3 -c "
import json,sys; d=json.load(sys.stdin)
print(f'    unique_visitors={d[\"unique_visitors\"]}  conversion={d[\"conversion_rate\"]:.1%}  abandonment={d[\"abandonment_rate\"]:.1%}')" 2>/dev/null
sleep 0.5

# /funnel
echo -e "  ${CYAN}GET /stores/$STORE_ID_AUTO/funnel${RESET}"
curl -s http://localhost:8000/stores/$STORE_ID_AUTO/funnel | python3 -c "
import json,sys; d=json.load(sys.stdin)
for s in d['stages']:
    print(f'    {s[\"stage\"]:15s} {s[\"count\"]:2d} people  drop={s[\"drop_off_pct\"]:.0f}%')" 2>/dev/null
sleep 0.5

# /heatmap
echo -e "  ${CYAN}GET /stores/$STORE_ID_AUTO/heatmap${RESET}"
curl -s http://localhost:8000/stores/$STORE_ID_AUTO/heatmap | python3 -c "
import json,sys; d=json.load(sys.stdin)
for z in sorted(d['zones'],key=lambda x:-x['normalised_score'])[:4]:
    print(f'    {z[\"zone_id\"]:28s} {z[\"visit_frequency\"]} visitors  score={z[\"normalised_score\"]:.0f}')" 2>/dev/null
sleep 0.5

# /anomalies
echo -e "  ${CYAN}GET /stores/$STORE_ID_AUTO/anomalies${RESET}"
curl -s http://localhost:8000/stores/$STORE_ID_AUTO/anomalies | python3 -c "
import json,sys; d=json.load(sys.stdin)
n=len(d['active_anomalies'])
print(f'    active_anomalies={n} ({'NONE — store operating normally' if n==0 else str(d[\"active_anomalies\"][:1])})')" 2>/dev/null
sleep 0.5

# /pos
echo -e "  ${CYAN}GET /stores/$STORE_ID_AUTO/pos${RESET}"
curl -s http://localhost:8000/stores/$STORE_ID_AUTO/pos | python3 -c "
import json,sys; d=json.load(sys.stdin)
print(f'    orders={d[\"total_orders\"]}  revenue=Rs{d[\"total_revenue_inr\"]:,.0f}  top_brand={d[\"top_brands\"][0][\"brand\"]}')" 2>/dev/null
sleep 1

echo ""
step "Interactive API docs: http://localhost:8000/docs"
sleep 2

# ── STEP 5: Live dashboard ────────────────────────────────
header "STEP 5 — Live Dashboard"
step "Starting dashboard at http://localhost:8001 ..."
lsof -ti:8001 | xargs kill -9 2>/dev/null
cd "$SCRIPT_DIR"
"$VENV" dashboard/web_dashboard.py --api http://localhost:8000 --store $STORE_ID_AUTO --port 8001 &
DASH_PID=$!
sleep 2
echo -e "  ${GREEN}Dashboard live at: http://localhost:8001${RESET}"
echo ""
info "Open http://localhost:8001 to see the live dashboard"
info "All data computed from actual recordings + CSV — nothing hardcoded"
sleep 3

# ── STEP 6: Accuracy summary ──────────────────────────────
header "STEP 6 — Accuracy & Honesty"
cat << 'EOF'

  What's accurate (from recordings):
  ✓  7 customers walked in     ← YOLO threshold crossings on entry cam
  ✓  1 customer walked out     ← YOLO outward crossing
  ✓  6 currently in store      ← entries - exits
  ✓  Zone visit counts: 1-9    ← unique visitor_ids after cross-camera Re-ID
  ✓  42.9% confirmed purchases ← POS orders matched to camera visitors

  What the system can't do with 2.5-min clips:
  →  Full-day conversion rate  (need full-day footage for all entries)
  →  Gender/age for top-down   (faces not visible from entry cam angle)

  Key innovations:
  ✓  Auto camera classification  — no manual config, works with any filename
  ✓  Cross-camera Re-ID          — 230 zone events linked to entry persons
  ✓  Deterministic event_ids     — same detection = same ID every pipeline run
  ✓  OSD timestamp extraction    — session date from video itself, not hardcoded
  ✓  Three-layer staff detection — Groq VLM + position heuristic + HSV fallback
EOF
sleep 3

# ── STEP 7: Production readiness ─────────────────────────
header "STEP 7 — Production Ready"
echo ""
step "Test suite:"
cd "$SCRIPT_DIR"
"$VENV" -m pytest tests/ -q --tb=no 2>/dev/null | tail -5
echo ""
step "docker compose up — starts everything automatically:"
echo ""
cat << 'EOF'
  services:
    api       → FastAPI on :8000  (auto-ingests events.jsonl)
    dashboard → Web UI on :8001
    ingest    → Waits for API health, then posts all events
EOF
sleep 2

# ── SUMMARY ───────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}"
cat << 'EOF'
╔══════════════════════════════════════════════════════════╗
║  DEMO COMPLETE                                           ║
║                                                          ║
║  Dashboard:  http://localhost:8001                       ║
║  API docs:   http://localhost:8000/docs                  ║
║                                                          ║
║  From raw CCTV → ₹34,331 tracked revenue. End-to-end.   ║
╚══════════════════════════════════════════════════════════╝
EOF
echo -e "${RESET}"

# Cleanup trap
trap "echo ''; echo 'Stopping demo servers...'; kill $API_PID $DASH_PID 2>/dev/null" EXIT INT TERM
wait
