"""
Anomaly detection:
  - BILLING_QUEUE_SPIKE  : queue depth > threshold in last 5 min
  - CONVERSION_DROP      : today's rate < 7-day avg by > 20%
  - DEAD_ZONE            : a zone with no visits in 30 min (during open hours)
  - STALE_FEED           : no events from store in > 10 min
"""

import uuid
from datetime import datetime, timezone, timedelta

from sqlalchemy import func, select, and_, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord
from models import Anomaly, AnomalyResponse, AnomalySeverity

QUEUE_SPIKE_THRESHOLD = 5      # people in billing at once
CONVERSION_DROP_PCT = 20.0     # % drop vs 7-day avg to trigger WARN
DEAD_ZONE_MINUTES = 30
STALE_FEED_MINUTES = 10


def _now_str():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def _get_reference_time(store_id: str, db) -> datetime:
    """Use the latest event time as 'now' so anomaly windows work on historical footage."""
    from sqlalchemy import select, func
    result = await db.execute(
        select(func.max(EventRecord.timestamp)).where(EventRecord.store_id == store_id)
    )
    last_ts = result.scalar()
    if last_ts:
        return datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


def _ago_from(ref: datetime, minutes: int) -> str:
    return (ref - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _days_ago_from(ref: datetime, days: int) -> str:
    return (ref - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day_start_from(ref: datetime) -> str:
    return ref.replace(hour=0, minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


async def get_anomalies(store_id: str, db: AsyncSession) -> AnomalyResponse:
    anomalies = []
    now = _now_str()
    ref = await _get_reference_time(store_id, db)

    # ── 1. Billing queue spike ──────────────────────────────────────
    queue_joins_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
            EventRecord.timestamp >= _ago_from(ref, 5),
            EventRecord.is_staff == False,
        ))
    )
    queue_depth = queue_joins_q.scalar() or 0
    if queue_depth >= QUEUE_SPIKE_THRESHOLD:
        severity = AnomalySeverity.CRITICAL if queue_depth >= QUEUE_SPIKE_THRESHOLD * 2 else AnomalySeverity.WARN
        anomalies.append(Anomaly(
            anomaly_id=str(uuid.uuid4()),
            anomaly_type="BILLING_QUEUE_SPIKE",
            severity=severity,
            description=f"Billing queue depth is {queue_depth} in the last 5 minutes.",
            suggested_action="Open additional checkout counters or deploy staff to billing area.",
            detected_at=now,
            zone_id="BILLING",
        ))

    # ── 2. Conversion drop vs 7-day avg ─────────────────────────────
    today_start = _day_start_from(ref)
    week_ago = _days_ago_from(ref, 7)

    today_entries_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(EventRecord.store_id == store_id, EventRecord.event_type == "ENTRY",
                    EventRecord.is_staff == False, EventRecord.timestamp >= today_start))
    )
    today_entries = today_entries_q.scalar() or 0

    today_billing_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
            EventRecord.zone_id.ilike("%billing%") | EventRecord.zone_id.ilike("%checkout%"),
            EventRecord.is_staff == False,
            EventRecord.timestamp >= today_start,
        ))
    )
    today_billing = today_billing_q.scalar() or 0
    today_rate = today_billing / today_entries if today_entries > 0 else 0

    hist_entries_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(EventRecord.store_id == store_id, EventRecord.event_type == "ENTRY",
                    EventRecord.is_staff == False, EventRecord.timestamp >= week_ago,
                    EventRecord.timestamp < today_start))
    )
    hist_entries = hist_entries_q.scalar() or 0

    hist_billing_q = await db.execute(
        select(func.count(distinct(EventRecord.visitor_id)))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
            EventRecord.zone_id.ilike("%billing%") | EventRecord.zone_id.ilike("%checkout%"),
            EventRecord.is_staff == False,
            EventRecord.timestamp >= week_ago,
            EventRecord.timestamp < today_start,
        ))
    )
    hist_billing = hist_billing_q.scalar() or 0
    hist_rate = hist_billing / hist_entries if hist_entries > 0 else None

    if hist_rate is not None and hist_rate > 0 and today_entries >= 10:
        drop_pct = (hist_rate - today_rate) / hist_rate * 100
        if drop_pct >= CONVERSION_DROP_PCT:
            severity = AnomalySeverity.CRITICAL if drop_pct >= 40 else AnomalySeverity.WARN
            anomalies.append(Anomaly(
                anomaly_id=str(uuid.uuid4()),
                anomaly_type="CONVERSION_DROP",
                severity=severity,
                description=f"Conversion rate {today_rate:.1%} is {drop_pct:.1f}% below 7-day avg {hist_rate:.1%}.",
                suggested_action="Review pricing, promotions, or staffing. Check for checkout friction.",
                detected_at=now,
            ))

    # ── 3. Dead zone (no visits in 30 min) ──────────────────────────
    zones_q = await db.execute(
        select(distinct(EventRecord.zone_id))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.zone_id.isnot(None),
            EventRecord.timestamp >= today_start,
        ))
    )
    all_zones = {row[0] for row in zones_q.all()}

    recent_zones_q = await db.execute(
        select(distinct(EventRecord.zone_id))
        .where(and_(
            EventRecord.store_id == store_id,
            EventRecord.zone_id.isnot(None),
            EventRecord.timestamp >= _ago_from(ref, DEAD_ZONE_MINUTES),
        ))
    )
    recent_zones = {row[0] for row in recent_zones_q.all()}

    dead_zones = all_zones - recent_zones
    for zone in sorted(dead_zones):
        anomalies.append(Anomaly(
            anomaly_id=str(uuid.uuid4()),
            anomaly_type="DEAD_ZONE",
            severity=AnomalySeverity.INFO,
            description=f"Zone '{zone}' has had no customer visits in the last {DEAD_ZONE_MINUTES} minutes.",
            suggested_action="Check display, signage, or stock levels in this zone.",
            detected_at=now,
            zone_id=zone,
        ))

    # ── 4. Stale feed — only fires during active store hours ─────────
    # Compare last event time against system clock only if the last event
    # is within the last 24 hours (i.e. live feed, not historical replay).
    last_event_q = await db.execute(
        select(func.max(EventRecord.timestamp))
        .where(EventRecord.store_id == store_id)
    )
    last_ts = last_event_q.scalar()
    if last_ts:
        last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        wall_lag_minutes = (datetime.now(timezone.utc) - last_dt).total_seconds() / 60
        # Only alert if the feed was active in the last 24h (live deployment)
        if wall_lag_minutes < 24 * 60 and wall_lag_minutes > STALE_FEED_MINUTES:
            anomalies.append(Anomaly(
                anomaly_id=str(uuid.uuid4()),
                anomaly_type="STALE_FEED",
                severity=AnomalySeverity.CRITICAL,
                description=f"No events received from store in {wall_lag_minutes:.1f} minutes.",
                suggested_action="Check camera connectivity and detection pipeline health.",
                detected_at=now,
            ))

    return AnomalyResponse(store_id=store_id, active_anomalies=anomalies)
