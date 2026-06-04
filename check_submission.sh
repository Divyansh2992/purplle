#!/usr/bin/env bash
# ============================================================
#  Submission Readiness Checklist
#  Run before submitting to verify everything is in order.
# ============================================================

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

PASS=0; FAIL=0
ok()   { echo "  ✅  $1"; PASS=$((PASS+1)); }
fail() { echo "  ❌  $1"; FAIL=$((FAIL+1)); }
warn() { echo "  ⚠️   $1"; }

echo ""
echo "╔══════════════════════════════════════╗"
echo "║  Submission Checklist                ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── ACCEPTANCE GATE ───────────────────────────────────────
echo "── Acceptance Gate ─────────────────────"

# docker-compose.yml exists
[ -f "$SCRIPT_DIR/docker-compose.yml" ] && ok "docker-compose.yml exists" || fail "docker-compose.yml MISSING"

# API Dockerfile
[ -f "$SCRIPT_DIR/app/Dockerfile" ] && ok "app/Dockerfile exists" || fail "app/Dockerfile MISSING"

# README
[ -f "$SCRIPT_DIR/README.md" ] && ok "README.md exists" || fail "README.md MISSING"
wc=$(wc -w < "$SCRIPT_DIR/README.md" 2>/dev/null || echo 0)
[ "$wc" -gt 200 ] && ok "README.md is non-trivial ($wc words)" || fail "README.md too short ($wc words)"

# DESIGN.md
[ -f "$SCRIPT_DIR/docs/DESIGN.md" ] && ok "docs/DESIGN.md exists" || fail "docs/DESIGN.md MISSING"
wc=$(wc -w < "$SCRIPT_DIR/docs/DESIGN.md" 2>/dev/null || echo 0)
[ "$wc" -gt 250 ] && ok "DESIGN.md is non-trivial ($wc words)" || fail "DESIGN.md too short ($wc words)"
grep -q "AI-Assisted Decisions" "$SCRIPT_DIR/docs/DESIGN.md" 2>/dev/null && ok "DESIGN.md has 'AI-Assisted Decisions' section" || fail "DESIGN.md missing 'AI-Assisted Decisions' section"

# CHOICES.md
[ -f "$SCRIPT_DIR/docs/CHOICES.md" ] && ok "docs/CHOICES.md exists" || fail "docs/CHOICES.md MISSING"
wc=$(wc -w < "$SCRIPT_DIR/docs/CHOICES.md" 2>/dev/null || echo 0)
[ "$wc" -gt 250 ] && ok "CHOICES.md is non-trivial ($wc words)" || fail "CHOICES.md too short ($wc words)"

# ── API ENDPOINTS ─────────────────────────────────────────
echo ""
echo "── API Endpoints ───────────────────────"

if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
    ok "API is running at localhost:8000"

    for ep in "/stores/$STORE_ID_AUTO/metrics" "/stores/$STORE_ID_AUTO/funnel" "/stores/$STORE_ID_AUTO/heatmap" "/stores/$STORE_ID_AUTO/anomalies" "/health"; do
        code=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:8000$ep" 2>/dev/null)
        [ "$code" = "200" ] && ok "$ep → 200" || fail "$ep → $code"
    done

    # Check metrics has non-zero visitors
    visitors=$(curl -s http://localhost:8000/stores/$STORE_ID_AUTO/metrics 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['total_entries'])" 2>/dev/null)
    [ "${visitors:-0}" -gt 0 ] && ok "Metrics: total_entries=$visitors (non-zero)" || warn "Metrics: total_entries=0 (no events ingested yet)"
else
    fail "API not running — start with: bash start.sh"
fi

# ── DETECTION PIPELINE ───────────────────────────────────
echo ""
echo "── Detection Pipeline ──────────────────"

[ -f "$SCRIPT_DIR/pipeline/analyse_cameras.py" ] && ok "analyse_cameras.py exists" || fail "Main pipeline script MISSING"
[ -f "$SCRIPT_DIR/pipeline/vlm_classifier.py" ] && ok "vlm_classifier.py (Groq + Gemini) exists" || fail "VLM classifier MISSING"
[ -f "$SCRIPT_DIR/pipeline/cross_camera_reid.py" ] && ok "cross_camera_reid.py exists" || fail "Cross-camera Re-ID MISSING"

[ -f "$SCRIPT_DIR/data/events.jsonl" ] && ok "data/events.jsonl exists (pipeline has run)" || warn "data/events.jsonl missing — run the pipeline first"
events=$(wc -l < "$SCRIPT_DIR/data/events.jsonl" 2>/dev/null || echo 0)
[ "$events" -gt 10 ] && ok "$events events in events.jsonl" || warn "events.jsonl has only $events lines"

# ── TESTS ─────────────────────────────────────────────────
echo ""
echo "── Test Coverage ───────────────────────"

if "$VENV" -m pytest "$SCRIPT_DIR/tests/" -q --tb=no 2>/dev/null | tail -1 | grep -q "passed"; then
    result=$("$VENV" -m pytest "$SCRIPT_DIR/tests/" -q --tb=no 2>/dev/null | tail -1)
    ok "Tests: $result"
else
    fail "Tests failing — run: python -m pytest tests/ -v"
fi

# Coverage
cov=$("$VENV" -m pytest "$SCRIPT_DIR/tests/" --cov="$SCRIPT_DIR/app" --cov-report=term -q 2>/dev/null | grep "TOTAL" | awk '{print $4}' | tr -d '%')
if [ -n "$cov" ] && [ "$cov" -ge 70 ] 2>/dev/null; then
    ok "Test coverage: ${cov}% (>70% required)"
else
    warn "Test coverage: ${cov:-unknown}% (target >70%)"
fi

# ── AI ENGINEERING ────────────────────────────────────────
echo ""
echo "── AI Engineering (Part D) ─────────────"

for f in test_pipeline.py test_metrics.py test_anomalies.py; do
    grep -q "PROMPT:" "$SCRIPT_DIR/tests/$f" 2>/dev/null && ok "$f has # PROMPT: block" || fail "$f missing # PROMPT: comment block"
done

decisions=$(grep -c "^## Decision" "$SCRIPT_DIR/docs/CHOICES.md" 2>/dev/null || echo 0)
[ "$decisions" -ge 3 ] && ok "CHOICES.md has $decisions decisions (≥3 required)" || fail "CHOICES.md has only $decisions decisions (need ≥3)"

grep -q "Groq\|Gemini\|VLM\|llm\|LLM" "$SCRIPT_DIR/docs/DESIGN.md" 2>/dev/null && ok "DESIGN.md documents VLM/AI usage" || fail "DESIGN.md missing VLM documentation"

# ── .ENV / SECRETS ────────────────────────────────────────
echo ""
echo "── Security ────────────────────────────"

[ -f "$SCRIPT_DIR/.gitignore" ] && ok ".gitignore exists" || fail ".gitignore MISSING"
grep -q "^\.env" "$SCRIPT_DIR/.gitignore" 2>/dev/null && ok ".env is gitignored" || fail ".env is NOT in .gitignore"
grep -q "^data/" "$SCRIPT_DIR/.gitignore" 2>/dev/null && ok "data/ is gitignored" || fail "data/ is NOT in .gitignore"
grep -q "^videos/" "$SCRIPT_DIR/.gitignore" 2>/dev/null && ok "videos/ is gitignored" || fail "videos/ is NOT in .gitignore"
[ -f "$SCRIPT_DIR/.env.example" ] && ok ".env.example exists (template for reviewers)" || warn ".env.example missing"

# ── SUMMARY ───────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  TOTAL: $PASS passed, $FAIL failed"
echo "════════════════════════════════════════"

if [ "$FAIL" -eq 0 ]; then
    echo ""
    echo "  ✅ Ready to submit!"
    echo "  1. Push to GitHub (private repo)"
    echo "  2. Invite reviewer handle"
    echo "  3. Record video using: bash demo.sh"
else
    echo ""
    echo "  ❌ Fix the $FAIL issues above before submitting"
fi
echo ""
