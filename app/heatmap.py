"""
Zone heatmap: visit frequency + avg dwell, normalised 0-100.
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

    rows = await db.execute(
        select(
            EventRecord.zone_id,
            func.count(distinct(EventRecord.visitor_id)).label("freq"),
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
        )
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL"]),
            EventRecord.zone_id.isnot(None),
            EventRecord.timestamp >= today_start,
        ))
        .group_by(EventRecord.zone_id)
    )
    data = rows.all()

    if not data:
        return HeatmapResponse(store_id=store_id, zones=[])

    max_freq = max((row.freq for row in data), default=1)

    # Count total sessions for confidence flag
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
            visit_frequency=row.freq,
            avg_dwell_ms=round(row.avg_dwell or 0, 1),
            normalised_score=round(row.freq / max_freq * 100, 1),
            data_confidence=confidence,
        )
        for row in data
    ]

    return HeatmapResponse(store_id=store_id, zones=zones)
