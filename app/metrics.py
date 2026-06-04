"""
Real-time metric computation for GET /stores/{id}/metrics.
All queries run against the live DB — no caching.
"""

from datetime import datetime, timezone, timedelta
from typing import Optional

from sqlalchemy import func, select, and_, text
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord
from models import StoreMetrics, ZoneDwell


BILLING_KEYWORDS = ("BILLING", "CHECKOUT", "COUNTER", "CASHIER")
STALE_MINUTES = 30  # sessions older than this excluded from "today"


def _is_billing(zone_id: str) -> bool:
    return any(k in (zone_id or "").upper() for k in BILLING_KEYWORDS)


async def _event_day_range(store_id: str, db: AsyncSession) -> tuple[str, str]:
    """
    Return the full timestamp range of all events for this store.
    Clips may span multiple days — use min→max to cover all of them.
    Falls back to system clock if no events exist.
    """
    result = await db.execute(
        select(func.min(EventRecord.timestamp), func.max(EventRecord.timestamp))
        .where(EventRecord.store_id == store_id)
    )
    row = result.one()
    if row[0] and row[1]:
        return row[0], row[1]
    # fallback
    now = datetime.now(timezone.utc)
    return "2000-01-01T00:00:00Z", now.strftime("%Y-%m-%dT%H:%M:%SZ")


async def get_store_metrics(store_id: str, db: AsyncSession) -> StoreMetrics:
    today_start, today_end = await _event_day_range(store_id, db)

    base = and_(
        EventRecord.store_id == store_id,
        EventRecord.is_staff == False,
        EventRecord.timestamp >= today_start,
        EventRecord.timestamp <= today_end,
    )

    # ── Total entries (raw count, not distinct) ───────────────────────
    entries_result = await db.execute(
        select(func.count(EventRecord.id))
        .where(and_(base, EventRecord.event_type == "ENTRY"))
    )
    total_entries = entries_result.scalar() or 0

    # ── Total exits ───────────────────────────────────────────────────
    exits_result = await db.execute(
        select(func.count(EventRecord.id))
        .where(and_(base, EventRecord.event_type == "EXIT"))
    )
    total_exits = exits_result.scalar() or 0

    currently_in_store = max(0, total_entries - total_exits)

    # ── Unique visitors (distinct visitor_ids who entered) ────────────
    uv_result = await db.execute(
        select(func.count(func.distinct(EventRecord.visitor_id)))
        .where(and_(base, EventRecord.event_type == "ENTRY"))
    )
    unique_visitors = uv_result.scalar() or 0

    # ── Conversion: only compute for dates that have BOTH entry AND billing ─
    # Find dates with entry events
    entry_dates_q = await db.execute(
        select(func.substr(EventRecord.timestamp, 1, 10))
        .distinct()
        .where(and_(base, EventRecord.event_type == "ENTRY"))
    )
    entry_dates = {row[0] for row in entry_dates_q.all()}

    converted = 0
    conv_denominator = 0
    for date in entry_dates:
        date_start = date + "T00:00:00Z"
        date_end   = date + "T23:59:59Z"
        date_base  = and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.timestamp >= date_start,
            EventRecord.timestamp <= date_end,
        )
        # Entries that day
        day_entries_q = await db.execute(
            select(func.count(func.distinct(EventRecord.visitor_id)))
            .where(and_(date_base, EventRecord.event_type == "ENTRY"))
        )
        day_entries = day_entries_q.scalar() or 0
        conv_denominator += day_entries

        # Billing visits that day
        day_billing_q = await db.execute(
            select(func.count(func.distinct(EventRecord.visitor_id)))
            .where(and_(
                date_base,
                EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
                EventRecord.zone_id.ilike("%billing%") | EventRecord.zone_id.ilike("%checkout%") | EventRecord.zone_id.ilike("%counter%"),
            ))
        )
        converted += day_billing_q.scalar() or 0

    # Cross-camera Re-ID required to accurately link entry visitors to billing visitors.
    # Without it, billing track IDs (e.g. "137") and entry IDs ("ID_60043") don't match.
    # Conversion rate is only valid when visitor_ids are shared across cameras.
    if conv_denominator > 0 and converted <= conv_denominator:
        conversion_rate = round(converted / conv_denominator, 4)
    else:
        conversion_rate = 0.0   # unreliable — cross-camera Re-ID not available

    # ── Avg dwell per zone ──────────────────────────────────────────
    dwell_result = await db.execute(
        select(
            EventRecord.zone_id,
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
            func.count(EventRecord.id).label("cnt"),
        )
        .where(
            and_(
                EventRecord.store_id == store_id,
                EventRecord.is_staff == False,
                EventRecord.event_type.in_(["ZONE_EXIT", "ZONE_DWELL"]),
                EventRecord.zone_id.isnot(None),
                EventRecord.timestamp >= today_start,
            )
        )
        .group_by(EventRecord.zone_id)
    )
    zone_dwells = [
        ZoneDwell(zone_id=row.zone_id, avg_dwell_ms=round(row.avg_dwell or 0, 1), visit_count=row.cnt)
        for row in dwell_result.all()
    ]

    # ── Queue depth (current active queues) ──────────────────────────
    queue_result = await db.execute(
        select(EventRecord.zone_id, func.count(EventRecord.id))
        .where(
            and_(
                EventRecord.store_id == store_id,
                EventRecord.event_type == "BILLING_QUEUE_JOIN",
                EventRecord.timestamp >= today_start,
            )
        )
        .group_by(EventRecord.zone_id)
    )
    queue_depth = {row[0]: row[1] for row in queue_result.all() if row[0]}

    # ── Abandonment rate ─────────────────────────────────────────────
    abandon_result = await db.execute(
        select(func.count(func.distinct(EventRecord.visitor_id)))
        .where(
            and_(
                EventRecord.store_id == store_id,
                EventRecord.is_staff == False,
                EventRecord.event_type == "BILLING_QUEUE_ABANDON",
                EventRecord.timestamp >= today_start,
            )
        )
    )
    abandoned = abandon_result.scalar() or 0
    billing_joins = sum(queue_depth.values()) + abandoned
    abandonment_rate = round(abandoned / billing_joins, 4) if billing_joins > 0 else 0.0

    data_confidence = "LOW" if unique_visitors < 20 else "HIGH"

    return StoreMetrics(
        store_id=store_id,
        as_of=today_end,
        total_entries=total_entries,
        total_exits=total_exits,
        currently_in_store=currently_in_store,
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_per_zone=zone_dwells,
        queue_depth=queue_depth,
        abandonment_rate=abandonment_rate,
        data_confidence=data_confidence,
    )
