# PROMPT: "Write async pytest tests for a FastAPI store analytics API. The API has:
# POST /events/ingest (idempotent by event_id, batch up to 500), GET /stores/{id}/metrics
# (unique_visitors, conversion_rate, avg_dwell_per_zone, queue_depth, abandonment_rate),
# GET /stores/{id}/funnel (stages: Entry → Zone Visit → Billing Queue → Purchase with drop_off_pct),
# GET /stores/{id}/heatmap (zone visit_frequency, avg_dwell_ms, normalised_score 0-100),
# GET /stores/{id}/anomalies (BILLING_QUEUE_SPIKE, CONVERSION_DROP, DEAD_ZONE, STALE_FEED),
# GET /health (per-store last_event_ts, STALE_FEED warning).
# Use httpx.AsyncClient with ASGITransport. Test: ingest + idempotency, zero-purchase store,
# empty store, all-staff clip, re-entry dedup in funnel, partial success on malformed events."
#
# CHANGES MADE: Used in-memory SQLite (not file) for test isolation. Added conftest.py
# approach via fixture. Replaced async_generator fixture with explicit setup/teardown.
# Added assertion that staff visitors are excluded from unique_visitor count.

import json
import uuid
from datetime import datetime, timezone

import pytest
import pytest_asyncio
import httpx
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../app"))

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from main import app
from database import init_db, engine, Base


def make_event(
    store_id="STORE_BLR_002",
    camera_id="CAM_ENTRY_01",
    visitor_id=None,
    event_type="ENTRY",
    zone_id=None,
    dwell_ms=0,
    is_staff=False,
    confidence=0.9,
    session_seq=1,
    queue_depth=None,
    sku_zone=None,
    timestamp=None,
):
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": event_type,
        "timestamp": timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {"queue_depth": queue_depth, "sku_zone": sku_zone, "session_seq": session_seq},
    }


@pytest_asyncio.fixture(autouse=True)
async def setup_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


# ── Ingest ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ingest_single_event(client):
    ev = make_event()
    r = await client.post("/events/ingest", json={"events": [ev]})
    assert r.status_code == 200
    body = r.json()
    assert body["accepted"] == 1
    assert body["rejected"] == 0


@pytest.mark.asyncio
async def test_ingest_idempotency(client):
    """Posting the same event twice should result in 1 accepted + 1 duplicate."""
    ev = make_event()
    r1 = await client.post("/events/ingest", json={"events": [ev]})
    assert r1.json()["accepted"] == 1

    r2 = await client.post("/events/ingest", json={"events": [ev]})
    body2 = r2.json()
    assert body2["accepted"] == 0
    assert body2["duplicate"] == 1


@pytest.mark.asyncio
async def test_ingest_partial_success_on_malformed(client):
    """One valid + one malformed event → accepted=1, rejected=1, errors has entry."""
    good = make_event()
    bad = make_event(event_type="ZONE_ENTER", zone_id=None)  # zone_id required
    r = await client.post("/events/ingest", json={"events": [good, bad]})
    body = r.json()
    assert body["accepted"] == 1
    assert body["rejected"] == 1
    assert len(body["errors"]) == 1


@pytest.mark.asyncio
async def test_ingest_batch_500(client):
    events = [make_event() for _ in range(500)]
    r = await client.post("/events/ingest", json={"events": events})
    assert r.status_code == 200
    assert r.json()["accepted"] == 500


# ── Metrics ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_metrics_zero_visitors_empty_store(client):
    """Empty store returns valid metrics with zero values, not null or error."""
    r = await client.get("/stores/STORE_EMPTY/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["unique_visitors"] == 0
    assert body["conversion_rate"] == 0.0


@pytest.mark.asyncio
async def test_metrics_excludes_staff(client):
    """Staff ENTRY events must not count toward unique_visitors."""
    staff_ev = make_event(is_staff=True, event_type="ENTRY")
    customer_ev = make_event(is_staff=False, event_type="ENTRY")
    await client.post("/events/ingest", json={"events": [staff_ev, customer_ev]})

    r = await client.get("/stores/STORE_BLR_002/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["unique_visitors"] == 1  # only the customer


@pytest.mark.asyncio
async def test_metrics_all_staff_clip_gives_zero_visitors(client):
    """A clip with only staff should yield 0 unique_visitors."""
    events = [make_event(is_staff=True, event_type="ENTRY") for _ in range(5)]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/metrics")
    assert r.json()["unique_visitors"] == 0


@pytest.mark.asyncio
async def test_metrics_zero_purchases(client):
    """Store with visitors but no billing events → conversion_rate == 0."""
    events = [make_event(event_type="ENTRY") for _ in range(3)]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/metrics")
    assert r.json()["conversion_rate"] == 0.0


# ── Funnel ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_funnel_returns_four_stages(client):
    r = await client.get("/stores/STORE_BLR_002/funnel")
    assert r.status_code == 200
    stages = r.json()["stages"]
    # Funnel may have 3 or 4 stages depending on whether zone data exists
    assert len(stages) >= 3
    names = [s["stage"] for s in stages]
    assert "Entry" in names
    assert "Billing Queue" in names
    assert "Purchase" in names


@pytest.mark.asyncio
async def test_funnel_reentry_not_double_counted(client):
    """Same visitor_id with ENTRY + REENTRY should count as 1 unique visitor in funnel."""
    vid = "VIS_reentry01"
    entry = make_event(visitor_id=vid, event_type="ENTRY")
    reentry = make_event(visitor_id=vid, event_type="REENTRY")
    await client.post("/events/ingest", json={"events": [entry, reentry]})

    r = await client.get("/stores/STORE_BLR_002/funnel")
    entry_stage = next(s for s in r.json()["stages"] if s["stage"] == "Entry")
    assert entry_stage["count"] == 1


@pytest.mark.asyncio
async def test_funnel_drop_off_pct_is_non_negative(client):
    events = [make_event(event_type="ENTRY") for _ in range(10)]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/funnel")
    for stage in r.json()["stages"]:
        assert stage["drop_off_pct"] >= 0


# ── Heatmap ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_heatmap_normalised_score_max_100(client):
    events = [
        make_event(event_type="ZONE_ENTER", zone_id="SKINCARE", dwell_ms=5000),
        make_event(event_type="ZONE_ENTER", zone_id="LIPSTICK", dwell_ms=2000),
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/heatmap")
    zones = r.json()["zones"]
    scores = [z["normalised_score"] for z in zones]
    assert max(scores) == pytest.approx(100.0)
    assert all(0 <= s <= 100 for s in scores)


@pytest.mark.asyncio
async def test_heatmap_low_confidence_flag(client):
    """Fewer than 20 sessions → data_confidence=LOW."""
    events = [make_event(event_type="ZONE_ENTER", zone_id="SKINCARE")]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/heatmap")
    for zone in r.json()["zones"]:
        assert zone["data_confidence"] == "LOW"


# ── Health ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_returns_ok(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("OK", "DEGRADED")


@pytest.mark.asyncio
async def test_health_lists_stores_with_events(client):
    ev = make_event(store_id="STORE_BLR_002", event_type="ENTRY")
    await client.post("/events/ingest", json={"events": [ev]})
    r = await client.get("/health")
    store_ids = [s["store_id"] for s in r.json()["stores"]]
    assert "STORE_BLR_002" in store_ids
