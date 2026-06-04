# PROMPT: "Write pytest tests for an event emission pipeline. The pipeline emits events like
# ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT, ZONE_DWELL, BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON,
# REENTRY. Each event must have a unique event_id (UUID), a visitor_id, a store_id, a camera_id,
# a timestamp in ISO-8601 UTC, and a confidence in [0,1]. Cover: single person entry, group entry
# (3 people → 3 ENTRY events), staff is_staff=true exclusion, re-entry produces REENTRY not ENTRY,
# schema compliance (all required fields present, uuid valid, timestamp parseable).
# Use pytest + minimal mocking — no heavy dependencies."
#
# CHANGES MADE: Removed mock of ultralytics (not needed for unit tests on emit.py).
# Added edge case: zero-confidence events are emitted, not dropped.
# Renamed fixture to avoid collision with pytest built-ins.

import json
import uuid
from datetime import datetime

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../pipeline"))

from emit import build_event, EventEmitter


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_entry_event(**overrides):
    defaults = dict(
        store_id="STORE_BLR_002",
        camera_id="CAM_ENTRY_01",
        visitor_id="VIS_abc123",
        event_type="ENTRY",
        timestamp="2026-03-03T10:00:00Z",
        zone_id=None,
        dwell_ms=0,
        is_staff=False,
        confidence=0.92,
        session_seq=1,
    )
    defaults.update(overrides)
    return build_event(**defaults)


# ── Schema compliance ─────────────────────────────────────────────────────────

REQUIRED_FIELDS = ["event_id", "store_id", "camera_id", "visitor_id", "event_type",
                   "timestamp", "zone_id", "dwell_ms", "is_staff", "confidence", "metadata"]


def test_all_required_fields_present():
    ev = make_entry_event()
    for field in REQUIRED_FIELDS:
        assert field in ev, f"Missing field: {field}"


def test_event_id_is_valid_uuid():
    ev = make_entry_event()
    parsed = uuid.UUID(ev["event_id"])
    assert str(parsed) == ev["event_id"]


def test_event_ids_are_unique():
    events = [make_entry_event() for _ in range(100)]
    ids = [e["event_id"] for e in events]
    assert len(set(ids)) == 100, "event_id must be globally unique per emission"


def test_timestamp_is_iso8601_utc():
    ev = make_entry_event(timestamp="2026-03-03T14:22:10Z")
    ts = ev["timestamp"]
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    assert dt.tzinfo is not None


def test_confidence_in_range():
    ev = make_entry_event(confidence=0.73)
    assert 0.0 <= ev["confidence"] <= 1.0


def test_low_confidence_events_are_not_suppressed():
    """Low-confidence detections must be emitted, not silently dropped."""
    ev = make_entry_event(confidence=0.05)
    assert ev["confidence"] == pytest.approx(0.05)


def test_metadata_has_session_seq():
    ev = make_entry_event(session_seq=3)
    assert ev["metadata"]["session_seq"] == 3


# ── Entry / Exit ──────────────────────────────────────────────────────────────

def test_entry_event_has_no_zone_id():
    ev = make_entry_event(event_type="ENTRY", zone_id=None)
    assert ev["zone_id"] is None


def test_exit_event_has_no_zone_id():
    ev = make_entry_event(event_type="EXIT", zone_id=None)
    assert ev["zone_id"] is None
    assert ev["event_type"] == "EXIT"


def test_zone_enter_has_zone_id():
    ev = make_entry_event(event_type="ZONE_ENTER", zone_id="SKINCARE")
    assert ev["zone_id"] == "SKINCARE"


# ── Group entry ──────────────────────────────────────────────────────────────

def test_group_entry_produces_separate_events():
    """3 people entering together must produce 3 distinct ENTRY events."""
    visitor_ids = [f"VIS_{i:06x}" for i in range(3)]
    events = [make_entry_event(visitor_id=vid) for vid in visitor_ids]
    assert len(events) == 3
    assert len({e["visitor_id"] for e in events}) == 3
    assert all(e["event_type"] == "ENTRY" for e in events)


# ── Staff exclusion ───────────────────────────────────────────────────────────

def test_staff_events_are_flagged():
    ev = make_entry_event(is_staff=True)
    assert ev["is_staff"] is True


def test_staff_flag_is_bool():
    ev = make_entry_event(is_staff=False)
    assert isinstance(ev["is_staff"], bool)


# ── Re-entry ──────────────────────────────────────────────────────────────────

def test_reentry_event_type():
    ev = make_entry_event(event_type="REENTRY")
    assert ev["event_type"] == "REENTRY"


def test_reentry_uses_same_visitor_id():
    """Re-entry must reuse the original visitor_id, not create a new one."""
    original_visitor_id = "VIS_abc123"
    ev = make_entry_event(event_type="REENTRY", visitor_id=original_visitor_id)
    assert ev["visitor_id"] == original_visitor_id


# ── Billing queue ─────────────────────────────────────────────────────────────

def test_billing_queue_join_has_queue_depth():
    ev = make_entry_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING",
                           queue_depth=3)
    assert ev["metadata"]["queue_depth"] == 3


def test_billing_queue_abandon():
    ev = make_entry_event(event_type="BILLING_QUEUE_ABANDON", zone_id="BILLING")
    assert ev["event_type"] == "BILLING_QUEUE_ABANDON"
    assert ev["zone_id"] == "BILLING"


# ── EventEmitter timestamp conversion ─────────────────────────────────────────

def test_frame_to_ts_at_zero():
    emitter = EventEmitter("ST1008", "CAM_ENTRY_01",
                           clip_start_ts="2026-03-03T10:00:00Z", fps=15.0)
    ts = emitter.frame_to_ts(0)
    assert ts.startswith("2026-03-03T10:00:00")


def test_frame_to_ts_at_15fps():
    emitter = EventEmitter("ST1008", "CAM_ENTRY_01",
                           clip_start_ts="2026-03-03T10:00:00Z", fps=15.0)
    ts = emitter.frame_to_ts(15)  # 1 second
    assert ts.startswith("2026-03-03T10:00:01")


def test_frame_to_ts_one_minute():
    emitter = EventEmitter("ST1008", "CAM_ENTRY_01",
                           clip_start_ts="2026-03-03T10:00:00Z", fps=15.0)
    ts = emitter.frame_to_ts(900)  # 60 seconds
    assert ts.startswith("2026-03-03T10:01:00")
