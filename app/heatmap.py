"""
Zone heatmap: visit frequency + avg dwell, normalised 0-100.

Counts ZONE_ENTER events per zone.
visitor_id after cross-camera Re-ID = same person across all cameras.
Normalised score shows relative zone activity (which areas are busier).
"""

from datetime import datetime, timezone
from sqlalchemy import func, select, and_, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord
from models import HeatmapResponse, HeatmapZone


async def _event_day_start(store_id: str, db: AsyncSession) -> str:
    result = await db.execute(
        select(func.min(EventRecord.timestamp)).where(EventRecord.store_id == store_id)
    )
    first_ts = result.scalar()
    return first_ts if first_ts else "2000-01-01T00:00:00Z"


async def get_heatmap(store_id: str, db: AsyncSession) -> HeatmapResponse:
    today_start = await _event_day_start(store_id, db)

    # Get confirmed entry visitor_ids (only people captured entering on entry camera)
    entry_ids_q = await db.execute(
        select(EventRecord.visitor_id)
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.event_type == "ENTRY",
            EventRecord.timestamp >= today_start,
        ))
    )
    confirmed_entry_ids = {r[0] for r in entry_ids_q.all()}

    # Count ZONE_ENTER only (not EXIT + DWELL which would triple-count same person)
    # unique visitor_id per zone = unique people who entered that zone
    rows = await db.execute(
        select(
            EventRecord.zone_id,
            func.count(distinct(EventRecord.visitor_id)).label("freq"),
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
        )
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.event_type == "ZONE_ENTER",   # only entry events, not exit/dwell
            EventRecord.zone_id.isnot(None),
            EventRecord.timestamp >= today_start,
        ))
        .group_by(EventRecord.zone_id)
    )
    data = rows.all()

    if not data:
        return HeatmapResponse(store_id=store_id, zones=[])

    max_freq = max((row.freq for row in data), default=1)

    # Confidence based on confirmed entries
    sessions_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.event_type == "ENTRY",
            EventRecord.timestamp >= today_start,
        ))
    )
    total_sessions = sessions_q.scalar() or 0
    confidence = "LOW" if total_sessions < 20 else "HIGH"

    zones = [
        HeatmapZone(
            zone_id=row.zone_id,
            visit_frequency=row.freq,       # unique visitor_ids in this zone
            avg_dwell_ms=round(row.avg_dwell or 0, 1),
            normalised_score=round(row.freq / max_freq * 100, 1),
            data_confidence=confidence,
        )
        for row in data
    ]

    return HeatmapResponse(store_id=store_id, zones=zones)
