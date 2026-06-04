"""
Event schema matching the competition's expected sample_events format.

Two event families:
  1. Entry/Exit (from entry camera):
     event_type: entry | exit
     Fields: id_token, store_code, camera_id, event_timestamp,
             is_staff, gender_pred, age_pred, age_bucket,
             is_face_hidden, group_id, group_size

  2. Zone events (from floor/billing cameras):
     event_type: zone_entered | zone_exited | queue_completed | queue_abandoned
     Fields: track_id, store_id, camera_id, zone_id, zone_name, zone_type,
             is_revenue_zone, event_time/queue_join_ts/etc,
             zone_hotspot_x, zone_hotspot_y, gender, age, age_bucket

  3. Queue events (from billing camera):
     event_type: queue_completed | queue_abandoned
     Extra fields: queue_event_id, queue_join_ts, queue_served_ts,
                   queue_exit_ts, wait_seconds, queue_position_at_join, abandoned
"""

import hashlib
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional


def _det_event_id(*parts) -> str:
    """
    Deterministic event_id — same inputs always produce the same UUID.
    This makes ingest idempotent across pipeline re-runs:
    same detection → same event_id → INSERT OR IGNORE deduplicates it.
    """
    key = "|".join(str(p) for p in parts)
    h   = hashlib.sha256(key.encode()).hexdigest()
    # Format as UUID v4 so it passes UUID validation
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{h[16:20]}-{h[20:32]}"


def _parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def age_bucket(age: int) -> str:
    if age < 18: return "Under 18"
    if age < 25: return "18-24"
    if age < 35: return "25-34"
    if age < 45: return "35-44"
    if age < 55: return "45-54"
    return "55+"


# ── Entry / Exit ──────────────────────────────────────────────────────────────

def build_entry_event(
    store_code: str,
    camera_id: str,
    id_token: str,
    event_timestamp: str,
    is_staff: bool,
    gender_pred: str = "Unknown",
    age_pred: Optional[int] = None,
    is_face_hidden: bool = False,
    group_id: Optional[str] = None,
    group_size: Optional[int] = None,
    event_type: str = "entry",
) -> dict:
    ev = {
        # Deterministic ID: same person + camera + timestamp = same event_id every run
        "event_id":         _det_event_id(store_code, camera_id, id_token, event_timestamp, event_type),
        "event_type":       event_type,
        "id_token":         id_token,
        "store_code":       store_code,
        "camera_id":        camera_id,
        "event_timestamp":  event_timestamp,
        "is_staff":         is_staff,
        "gender_pred":      gender_pred if not is_face_hidden else "Unknown",
        "age_pred":         age_pred,
        "age_bucket":       age_bucket(age_pred) if age_pred else None,
        "is_face_hidden":   is_face_hidden,
        "group_id":         group_id,
        "group_size":       group_size,
    }
    return ev


# ── Zone entered / exited ─────────────────────────────────────────────────────

def build_zone_event(
    event_type: str,
    track_id: int,
    store_id: str,
    camera_id: str,
    zone_id: str,
    zone_name: str,
    zone_type: str,
    is_revenue_zone: bool,
    event_time: str,
    hotspot_x: float,
    hotspot_y: float,
    gender: str = "Unknown",
    age: Optional[int] = None,
) -> dict:
    return {
        # Deterministic: same track entering same zone at same time = same event
        "event_id":         _det_event_id(store_id, camera_id, track_id, zone_id, event_type, event_time),
        "event_type":       event_type,
        "track_id":         track_id,
        "store_id":         store_id,
        "camera_id":        camera_id,
        "zone_id":          zone_id,
        "zone_name":        zone_name,
        "zone_type":        zone_type,
        "is_revenue_zone":  "Yes" if is_revenue_zone else "No",
        "event_time":       event_time,
        "zone_hotspot_x":   round(hotspot_x, 1),
        "zone_hotspot_y":   round(hotspot_y, 1),
        "gender":           gender,
        "age":              age,
        "age_bucket":       age_bucket(age) if age else None,
    }


# ── Queue events ──────────────────────────────────────────────────────────────

def build_queue_event(
    event_type: str,
    track_id: int,
    store_id: str,
    camera_id: str,
    zone_id: str,
    zone_name: str,
    queue_join_ts: str,
    queue_exit_ts: str,
    queue_served_ts: Optional[str],
    wait_seconds: int,
    queue_position_at_join: int,
    hotspot_x: float,
    hotspot_y: float,
    gender: str = "Unknown",
    age: Optional[int] = None,
) -> dict:
    abandoned = event_type == "queue_abandoned"
    return {
        # Deterministic: same track joining same queue at same time = same event
        "queue_event_id":          _det_event_id(store_id, camera_id, track_id, zone_id, queue_join_ts),
        "event_type":              event_type,
        "track_id":                track_id,
        "store_id":                store_id,
        "camera_id":               camera_id,
        "zone_id":                 zone_id,
        "zone_name":               zone_name,
        "zone_type":               "BILLING",
        "is_revenue_zone":         "Yes",
        "queue_join_ts":           queue_join_ts,
        "queue_served_ts":         queue_served_ts,
        "queue_exit_ts":           queue_exit_ts,
        "wait_seconds":            wait_seconds,
        "queue_position_at_join":  queue_position_at_join,
        "abandoned":               abandoned,
        "zone_hotspot_x":          round(hotspot_x, 1),
        "zone_hotspot_y":          round(hotspot_y, 1),
        "gender":                  gender,
        "age":                     age,
        "age_bucket":              age_bucket(age) if age else None,
    }


# ── Timestamp helper ──────────────────────────────────────────────────────────

class EventEmitter:
    def __init__(
        self,
        store_id: str,
        camera_id: str,
        clip_start_ts: str = "2026-04-10T14:38:00Z",
        fps: float = 30.0,
    ):
        self.store_id  = store_id
        self.camera_id = camera_id
        self.fps       = fps
        self._start    = _parse_ts(clip_start_ts)

    def frame_to_ts(self, frame_idx: int) -> str:
        dt = self._start + timedelta(seconds=frame_idx / self.fps)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]  # millisecond precision


# ── Legacy compatibility (used by older tests) ────────────────────────────────

def build_event(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    event_type: str,
    timestamp: str,
    zone_id: Optional[str],
    dwell_ms: int,
    is_staff: bool,
    confidence: float,
    session_seq: int,
    queue_depth: Optional[int] = None,
    sku_zone: Optional[str] = None,
) -> dict:
    """Legacy format — kept for test compatibility. New code uses build_entry_event etc."""
    import uuid as _uuid
    return {
        "event_id":   str(_uuid.uuid4()),
        "store_id":   store_id,
        "camera_id":  camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp":  timestamp,
        "zone_id":    zone_id,
        "dwell_ms":   dwell_ms,
        "is_staff":   is_staff,
        "confidence": round(confidence, 4),
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone":    sku_zone,
            "session_seq": session_seq,
        },
    }
