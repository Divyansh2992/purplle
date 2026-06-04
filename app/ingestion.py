"""
Event ingestion: validate, deduplicate, persist.
Idempotent by event_id — calling twice with the same payload is safe.
"""

import logging
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from database import EventRecord
from models import Event, IngestResponse

logger = logging.getLogger(__name__)

VALID_EVENT_TYPES = {
    # Old schema
    "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL",
    "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY",
    # New schema (matches sample_events)
    "entry", "exit", "zone_entered", "zone_exited",
    "queue_completed", "queue_abandoned",
}


async def ingest_events(events: list[Event], db: AsyncSession) -> IngestResponse:
    accepted = 0
    rejected = 0
    duplicate = 0
    errors = []

    for ev in events:
        try:
            _validate(ev)
        except ValueError as e:
            rejected += 1
            errors.append({"event_id": ev.event_id, "error": str(e)})
            continue

        record = EventRecord(
            event_id=ev.event_id,
            store_id=ev.store_id,
            camera_id=ev.camera_id,
            visitor_id=ev.visitor_id,
            event_type=ev.event_type.value,
            timestamp=ev.timestamp,
            zone_id=ev.zone_id,
            dwell_ms=ev.dwell_ms,
            is_staff=ev.is_staff,
            confidence=ev.confidence,
            queue_depth=ev.metadata.queue_depth,
            sku_zone=ev.metadata.sku_zone,
            session_seq=ev.metadata.session_seq,
        )

        try:
            # INSERT OR IGNORE → idempotent
            stmt = sqlite_insert(EventRecord).values(
                event_id=record.event_id,
                store_id=record.store_id,
                camera_id=record.camera_id,
                visitor_id=record.visitor_id,
                event_type=record.event_type,
                timestamp=record.timestamp,
                zone_id=record.zone_id,
                dwell_ms=record.dwell_ms,
                is_staff=record.is_staff,
                confidence=record.confidence,
                queue_depth=record.queue_depth,
                sku_zone=record.sku_zone,
                session_seq=record.session_seq,
            ).on_conflict_do_nothing(index_elements=["event_id"])

            result = await db.execute(stmt)
            await db.commit()

            if result.rowcount == 0:
                duplicate += 1
            else:
                accepted += 1

        except Exception as e:
            await db.rollback()
            rejected += 1
            errors.append({"event_id": ev.event_id, "error": f"DB error: {str(e)}"})
            logger.error("DB insert failed for %s: %s", ev.event_id, e)

    return IngestResponse(
        accepted=accepted,
        rejected=rejected,
        duplicate=duplicate,
        errors=errors,
    )


async def ingest_raw_events(events: list[dict], db: AsyncSession) -> dict:
    """
    Ingest new-format events (entry, zone_entered, queue_completed, etc.)
    Normalises event_type to uppercase DB format so all existing metric queries work.
    Idempotent by queue_event_id or generated key.
    """
    import uuid as _uuid

    # Map new lowercase event types → DB uppercase equivalents
    TYPE_MAP = {
        "entry":           "ENTRY",
        "exit":            "EXIT",
        "zone_entered":    "ZONE_ENTER",
        "zone_exited":     "ZONE_EXIT",
        "queue_completed": "BILLING_QUEUE_JOIN",
        "queue_abandoned": "BILLING_QUEUE_ABANDON",
    }

    accepted = duplicate = rejected = 0
    errors = []

    for ev in events:
        raw_type = ev.get("event_type", "")
        ev_type  = TYPE_MAP.get(raw_type, raw_type.upper())

        if ev_type not in VALID_EVENT_TYPES:
            rejected += 1
            errors.append({"error": f"Unknown event_type: {raw_type}"})
            continue

        # Map new schema → DB columns
        event_id   = ev.get("queue_event_id") or str(_uuid.uuid4())
        store_id   = ev.get("store_id") or ev.get("store_code", "")
        camera_id  = ev.get("camera_id", "")
        # Priority: visitor_id (already set by cross-camera Re-ID) > id_token (entry cam) > track_id (fallback)
        visitor_id = ev.get("visitor_id") or ev.get("id_token") or str(ev.get("track_id", ""))
        raw_ts     = (ev.get("event_timestamp") or ev.get("event_time") or
                      ev.get("queue_join_ts", ""))
        timestamp  = raw_ts[:19].replace("T", "T") + "Z" if raw_ts else ""
        zone_id    = ev.get("zone_id")
        # dwell_seconds comes from zone_exited; wait_seconds from queue events
        dwell_ms   = int((ev.get("dwell_seconds") or ev.get("wait_seconds") or 0) * 1000)
        is_staff   = bool(ev.get("is_staff", False))
        confidence = 0.9

        try:
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert
            stmt = sqlite_insert(EventRecord).values(
                event_id=event_id,
                store_id=store_id,
                camera_id=camera_id,
                visitor_id=visitor_id,
                event_type=ev_type,
                timestamp=timestamp,
                zone_id=zone_id,
                dwell_ms=dwell_ms,
                is_staff=is_staff,
                confidence=confidence,
                queue_depth=ev.get("queue_position_at_join"),
                sku_zone=ev.get("zone_name"),
                session_seq=0,
            ).on_conflict_do_nothing(index_elements=["event_id"])

            result = await db.execute(stmt)
            await db.commit()
            if result.rowcount == 0:
                duplicate += 1
            else:
                accepted += 1
        except Exception as e:
            await db.rollback()
            rejected += 1
            errors.append({"error": str(e)})

    return {"accepted": accepted, "duplicate": duplicate, "rejected": rejected, "errors": errors}


def _validate(ev: Event):
    if ev.event_type.value not in VALID_EVENT_TYPES:
        raise ValueError(f"Unknown event_type: {ev.event_type}")
    if ev.event_type.value in ("ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL",
                                "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON"):
        if not ev.zone_id:
            raise ValueError(f"{ev.event_type} requires zone_id")
    if ev.confidence < 0 or ev.confidence > 1:
        raise ValueError("confidence must be in [0, 1]")
