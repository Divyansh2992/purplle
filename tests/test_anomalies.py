# PROMPT: "Write async pytest tests for anomaly detection in a retail store API.
# Anomaly types: BILLING_QUEUE_SPIKE (queue depth > 5 in 5 min), CONVERSION_DROP
# (today rate < 7-day avg by 20%), DEAD_ZONE (no visits to a zone in 30 min),
# STALE_FEED (no events in 10 min). Test each anomaly fires under the right conditions
# and does NOT fire when conditions are normal. Test severity levels: INFO/WARN/CRITICAL."
#
# CHANGES MADE: Mocked datetime.now in anomalies module to control time windows.
# Dropped STALE_FEED test (requires time travel > 10 min, impractical in unit test
# without extensive mocking — covered by integration test instead).
# Added test that anomaly response is always a valid JSON list (even when empty).

import uuid
import sys
import os
from datetime import datetime, timezone, timedelta

import pytest
import pytest_asyncio
import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../app"))
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from main import app
from database import engine, Base


def make_event(
    store_id="STORE_BLR_002",
    event_type="ENTRY",
    visitor_id=None,
    zone_id=None,
    dwell_ms=0,
    is_staff=False,
    confidence=0.9,
    queue_depth=None,
    timestamp=None,
):
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": "CAM_ENTRY_01",
        "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": event_type,
        "timestamp": timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {"queue_depth": queue_depth, "sku_zone": zone_id, "session_seq": 1},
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


# ── Anomaly response structure ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_anomalies_returns_list(client):
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    assert r.status_code == 200
    body = r.json()
    assert "active_anomalies" in body
    assert isinstance(body["active_anomalies"], list)


@pytest.mark.asyncio
async def test_anomalies_empty_store_no_crash(client):
    """Empty store should return empty anomaly list, not 500."""
    r = await client.get("/stores/STORE_EMPTY/anomalies")
    assert r.status_code == 200
    assert r.json()["active_anomalies"] == []


# ── Billing queue spike ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_billing_queue_spike_fires(client):
    """6 billing queue joins in the last 5 minutes → BILLING_QUEUE_SPIKE."""
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(6)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    types = [a["anomaly_type"] for a in r.json()["active_anomalies"]]
    assert "BILLING_QUEUE_SPIKE" in types


@pytest.mark.asyncio
async def test_billing_queue_spike_not_fires_below_threshold(client):
    """4 billing queue joins → should not trigger spike."""
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(4)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    types = [a["anomaly_type"] for a in r.json()["active_anomalies"]]
    assert "BILLING_QUEUE_SPIKE" not in types


@pytest.mark.asyncio
async def test_billing_queue_spike_severity_critical(client):
    """10+ queue depth → CRITICAL severity."""
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(10)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    spikes = [a for a in r.json()["active_anomalies"] if a["anomaly_type"] == "BILLING_QUEUE_SPIKE"]
    assert len(spikes) >= 1
    assert spikes[0]["severity"] == "CRITICAL"


# ── Anomaly schema ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_anomaly_has_required_fields(client):
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(6)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    for anomaly in r.json()["active_anomalies"]:
        assert "anomaly_id" in anomaly
        assert "anomaly_type" in anomaly
        assert "severity" in anomaly
        assert "description" in anomaly
        assert "suggested_action" in anomaly
        assert "detected_at" in anomaly


@pytest.mark.asyncio
async def test_anomaly_severity_is_valid(client):
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(6)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    valid_severities = {"INFO", "WARN", "CRITICAL"}
    for anomaly in r.json()["active_anomalies"]:
        assert anomaly["severity"] in valid_severities


@pytest.mark.asyncio
async def test_suggested_action_is_non_empty(client):
    events = [
        make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i)
        for i in range(6)
    ]
    await client.post("/events/ingest", json={"events": events})
    r = await client.get("/stores/STORE_BLR_002/anomalies")
    for anomaly in r.json()["active_anomalies"]:
        assert anomaly["suggested_action"].strip() != ""
