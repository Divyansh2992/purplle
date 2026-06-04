"""
Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase
Session is the unit — re-entries must not double-count a visitor.
"""

from datetime import datetime, timezone
from sqlalchemy import func, select, and_, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord
from models import FunnelResponse, FunnelStage


async def _event_day_start(store_id: str, db: AsyncSession) -> str:
    """Return earliest event timestamp — covers multi-day clip datasets."""
    result = await db.execute(
        select(func.min(EventRecord.timestamp)).where(EventRecord.store_id == store_id)
    )
    first_ts = result.scalar()
    return first_ts if first_ts else "2000-01-01T00:00:00Z"


async def get_funnel(store_id: str, db: AsyncSession) -> FunnelResponse:
    today_start = await _event_day_start(store_id, db)

    base_filter = and_(
        EventRecord.store_id == store_id,
        EventRecord.is_staff == False,
        EventRecord.timestamp >= today_start,
    )

    # Stage 1: unique visitors who entered
    entries_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(base_filter, EventRecord.event_type == "ENTRY"))
    )
    entries = entries_q.scalar() or 0

    # Stage 2: zone visitors on the SAME dates that have entry events
    # Avoids cross-date inflation when floor camera is from a different day than entry camera
    entry_dates_q = await db.execute(
        select(func.substr(EventRecord.timestamp, 1, 10))
        .distinct()
        .where(and_(base_filter, EventRecord.event_type == "ENTRY"))
    )
    entry_dates = [r[0] for r in entry_dates_q.all()]

    # Zone visits: only floor cameras (not billing) on same dates as entries
    # Billing camera zone events inflate the count beyond actual shoppers
    billing_cam_filter = ~(
        EventRecord.camera_id.ilike("%billing%") |
        EventRecord.camera_id.ilike("%cash%")
    )
    if entry_dates:
        zone_date_filter = and_(
            base_filter,
            EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            func.substr(EventRecord.timestamp, 1, 10).in_(entry_dates),
            billing_cam_filter,
        )
    else:
        zone_date_filter = and_(
            base_filter,
            EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            billing_cam_filter,
        )

    zone_visits_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(zone_date_filter)
    )
    zone_visits = zone_visits_q.scalar() or 0

    # Stage 3: visitors who joined billing queue
    billing_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(
            base_filter,
            EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
            EventRecord.zone_id.ilike("%billing%") | EventRecord.zone_id.ilike("%checkout%") | EventRecord.zone_id.ilike("%counter%"),
        ))
    )
    billing = billing_q.scalar() or 0

    # Stage 4: purchases — visitors in billing zone NOT followed by ABANDON
    # Proxy: billing visitors minus abandoners
    abandon_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(base_filter, EventRecord.event_type == "BILLING_QUEUE_ABANDON"))
    )
    abandoned = abandon_q.scalar() or 0
    purchases = max(0, billing - abandoned)

    # Each funnel stage must be ≤ previous — cap and drop_pct are always non-negative
    zone_visits_capped = min(zone_visits, entries) if entries > 0 else zone_visits
    # For billing: use entries as denominator when no zone data (cross-camera limitation)
    prev_for_billing   = zone_visits_capped if zone_visits_capped > 0 else entries
    billing_capped     = min(billing, prev_for_billing)
    purchases_capped   = min(purchases, billing_capped)

    def drop_pct(current: int, prev: int) -> float:
        if prev == 0:
            return 0.0
        return round(max(0.0, (prev - current) / prev * 100), 2)

    # Only include Zone Visit stage if we actually have floor camera data for that date
    has_zone_data = zone_visits_capped > 0
    if has_zone_data:
        stages = [
            FunnelStage(stage="Entry",         count=entries,            drop_off_pct=0.0),
            FunnelStage(stage="Zone Visit",    count=zone_visits_capped, drop_off_pct=drop_pct(zone_visits_capped, entries)),
            FunnelStage(stage="Billing Queue", count=billing_capped,     drop_off_pct=drop_pct(billing_capped, zone_visits_capped)),
            FunnelStage(stage="Purchase",      count=purchases_capped,   drop_off_pct=drop_pct(purchases_capped, billing_capped)),
        ]
    else:
        # No floor camera data — skip Zone Visit, show 3-stage funnel
        stages = [
            FunnelStage(stage="Entry",         count=entries,          drop_off_pct=0.0),
            FunnelStage(stage="Billing Queue", count=billing_capped,   drop_off_pct=drop_pct(billing_capped, entries)),
            FunnelStage(stage="Purchase",      count=purchases_capped, drop_off_pct=drop_pct(purchases_capped, billing_capped)),
        ]

    return FunnelResponse(store_id=store_id, stages=stages)
