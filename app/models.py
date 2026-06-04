"""Pydantic schemas for events and API responses."""

from datetime import datetime
from enum import Enum
from typing import Optional
import uuid

from pydantic import BaseModel, Field, field_validator


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0


class Event(BaseModel):
    event_id: str = Field(..., description="UUID v4 — must be globally unique")
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: EventType
    timestamp: str  # ISO-8601 UTC
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        datetime.fromisoformat(v.replace("Z", "+00:00"))
        return v

    @field_validator("event_id")
    @classmethod
    def validate_uuid(cls, v: str) -> str:
        uuid.UUID(v)
        return v


class IngestRequest(BaseModel):
    events: list[Event] = Field(..., max_length=500)


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    duplicate: int
    errors: list[dict] = []


# ── Metrics ──────────────────────────────────────────────────────────────────

class ZoneDwell(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class StoreMetrics(BaseModel):
    store_id: str
    as_of: str
    # Entry / Exit (from entry cameras)
    total_entries: int = 0
    total_exits: int = 0
    currently_in_store: int = 0   # entries - exits
    unique_visitors: int          # distinct visitor IDs who entered
    # Conversion
    conversion_rate: float
    # Zone analytics
    avg_dwell_per_zone: list[ZoneDwell]
    queue_depth: dict[str, int]
    abandonment_rate: float
    data_confidence: str = "HIGH"


# ── Funnel ───────────────────────────────────────────────────────────────────

class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class FunnelResponse(BaseModel):
    store_id: str
    stages: list[FunnelStage]


# ── Heatmap ──────────────────────────────────────────────────────────────────

class HeatmapZone(BaseModel):
    zone_id: str
    visit_frequency: int
    avg_dwell_ms: float
    normalised_score: float  # 0–100
    data_confidence: str = "HIGH"


class HeatmapResponse(BaseModel):
    store_id: str
    zones: list[HeatmapZone]


# ── Anomalies ────────────────────────────────────────────────────────────────

class AnomalySeverity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class Anomaly(BaseModel):
    anomaly_id: str
    anomaly_type: str
    severity: AnomalySeverity
    description: str
    suggested_action: str
    detected_at: str
    zone_id: Optional[str] = None


class AnomalyResponse(BaseModel):
    store_id: str
    active_anomalies: list[Anomaly]


# ── Health ───────────────────────────────────────────────────────────────────

class StoreHealth(BaseModel):
    store_id: str
    last_event_ts: Optional[str]
    lag_seconds: Optional[float]
    status: str  # OK | STALE_FEED | NO_DATA


class HealthResponse(BaseModel):
    status: str
    service: str = "store-intelligence-api"
    stores: list[StoreHealth]
