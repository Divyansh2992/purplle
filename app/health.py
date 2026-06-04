"""
/health endpoint — service status + per-store last event lag.
"""

from datetime import datetime, timezone, timedelta

from sqlalchemy import func, select, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord
from models import HealthResponse, StoreHealth

STALE_THRESHOLD_MINUTES = 10


async def get_health(db: AsyncSession) -> HealthResponse:
    now = datetime.now(timezone.utc)

    try:
        stores_q = await db.execute(select(distinct(EventRecord.store_id)))
        store_ids = [row[0] for row in stores_q.all()]
    except Exception:
        return HealthResponse(status="DEGRADED", stores=[])

    store_health = []
    for store_id in store_ids:
        last_q = await db.execute(
            select(func.max(EventRecord.timestamp))
            .where(EventRecord.store_id == store_id)
        )
        last_ts = last_q.scalar()

        if not last_ts:
            store_health.append(StoreHealth(store_id=store_id, last_event_ts=None, lag_seconds=None, status="NO_DATA"))
            continue

        last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        lag_seconds = (now - last_dt).total_seconds()
        status = "STALE_FEED" if lag_seconds > STALE_THRESHOLD_MINUTES * 60 else "OK"
        store_health.append(StoreHealth(
            store_id=store_id,
            last_event_ts=last_ts,
            lag_seconds=round(lag_seconds, 1),
            status=status,
        ))

    overall = "OK"
    if any(s.status == "STALE_FEED" for s in store_health):
        overall = "DEGRADED"

    return HealthResponse(status=overall, stores=store_health)
