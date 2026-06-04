"""
Per-date metrics — breaks down all available data by recording date.
Each date shows only what was recorded on that day.
"""

from sqlalchemy import func, select, and_, distinct, text
from sqlalchemy.ext.asyncio import AsyncSession

from database import EventRecord


async def get_metrics_by_date(store_id: str, db: AsyncSession) -> list[dict]:
    """Return one metrics dict per unique date in the events table."""

    # Get all distinct dates that have events for this store
    dates_q = await db.execute(
        select(func.substr(EventRecord.timestamp, 1, 10).label("date"))
        .where(EventRecord.store_id == store_id)
        .distinct()
        .order_by(text("date"))
    )
    dates = [row[0] for row in dates_q.all()]

    results = []
    for date in dates:
        date_start = date + "T00:00:00Z"
        date_end   = date + "T23:59:59Z"

        base = and_(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.timestamp >= date_start,
            EventRecord.timestamp <= date_end,
        )

        # Entries
        entries_q = await db.execute(
            select(func.count(EventRecord.id))
            .where(and_(base, EventRecord.event_type == "ENTRY"))
        )
        total_entries = entries_q.scalar() or 0

        # Exits
        exits_q = await db.execute(
            select(func.count(EventRecord.id))
            .where(and_(base, EventRecord.event_type == "EXIT"))
        )
        total_exits = exits_q.scalar() or 0

        # Unique visitors (distinct visitor_ids)
        uv_q = await db.execute(
            select(func.count(distinct(EventRecord.visitor_id)))
            .where(and_(base, EventRecord.event_type == "ENTRY"))
        )
        unique_visitors = uv_q.scalar() or 0

        # Zone visits
        zone_q = await db.execute(
            select(func.count(distinct(EventRecord.visitor_id)))
            .where(and_(base, EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_EXIT"])))
        )
        zone_visitors = zone_q.scalar() or 0

        # Billing queue joins
        billing_q = await db.execute(
            select(func.count(distinct(EventRecord.visitor_id)))
            .where(and_(
                base,
                EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
                EventRecord.zone_id.ilike("%billing%") |
                EventRecord.zone_id.ilike("%checkout%") |
                EventRecord.zone_id.ilike("%counter%"),
            ))
        )
        billing_visitors = billing_q.scalar() or 0

        # Queue abandons
        abandon_q = await db.execute(
            select(func.count(EventRecord.id))
            .where(and_(base, EventRecord.event_type == "BILLING_QUEUE_ABANDON"))
        )
        abandons = abandon_q.scalar() or 0

        # Top zones by UNIQUE visitor count (deduplicated via cross-camera Re-ID)
        top_zones_q = await db.execute(
            select(
                EventRecord.zone_id,
                func.count(distinct(EventRecord.visitor_id)).label("cnt")
            )
            .where(and_(base, EventRecord.event_type == "ZONE_ENTER",
                        EventRecord.zone_id.isnot(None)))
            .group_by(EventRecord.zone_id)
            .order_by(text("cnt DESC"))
            .limit(5)
        )
        top_zones = [{"zone_id": r[0], "visits": r[1]} for r in top_zones_q.all()]

        # Avg dwell per zone
        dwell_q = await db.execute(
            select(EventRecord.zone_id, func.avg(EventRecord.dwell_ms).label("avg_dwell"),
                   func.count(EventRecord.id).label("cnt"))
            .where(and_(base, EventRecord.event_type == "ZONE_EXIT",
                        EventRecord.zone_id.isnot(None), EventRecord.dwell_ms > 0))
            .group_by(EventRecord.zone_id)
        )
        zone_dwell = [
            {"zone_id": r[0], "avg_dwell_s": round((r[1] or 0) / 1000, 1), "samples": r[2]}
            for r in dwell_q.all()
        ]

        # What cameras were active this day
        cams_q = await db.execute(
            select(distinct(EventRecord.camera_id))
            .where(and_(EventRecord.store_id == store_id,
                        EventRecord.timestamp >= date_start,
                        EventRecord.timestamp <= date_end))
        )
        cameras = sorted([r[0] for r in cams_q.all()])

        # Event type summary
        events_q = await db.execute(
            select(EventRecord.event_type, func.count(EventRecord.id).label("cnt"))
            .where(and_(EventRecord.store_id == store_id,
                        EventRecord.timestamp >= date_start,
                        EventRecord.timestamp <= date_end))
            .group_by(EventRecord.event_type)
        )
        event_summary = {r[0]: r[1] for r in events_q.all()}

        # Conversion rate = POS-matched purchases / entries (same as metrics.py)
        # Reaching the billing counter ≠ purchasing — use POS file for truth
        import os as _os, json as _json
        pos_file = _os.getenv("POS_FILE", "../data/pos_transactions.jsonl")
        purchased_this_date = 0
        try:
            with open(pos_file) as _pf:
                for _pl in _pf:
                    _pl = _pl.strip()
                    if not _pl:
                        continue
                    try:
                        txn = _json.loads(_pl)
                        txn_date = txn.get("timestamp", "")[:10]
                        if (txn.get("store_id","").upper() == store_id.upper()
                                and txn_date == date
                                and txn.get("converted_visitor_ids")):
                            purchased_this_date += 1
                    except Exception:
                        pass
        except FileNotFoundError:
            pass

        if unique_visitors > 0 and purchased_this_date > 0:
            conv = round(min(purchased_this_date / unique_visitors, 1.0), 4)
        elif unique_visitors > 0 and billing_visitors > 0:
            conv = None   # have billing data but no POS match — not computable
        else:
            conv = None

        results.append({
            "date":              date,
            "cameras_active":    cameras,
            "total_entries":     total_entries,
            "total_exits":       total_exits,
            "currently_in_store": max(0, total_entries - total_exits),
            "unique_visitors":   unique_visitors,
            "zone_visitors":     zone_visitors,
            "billing_visitors":  billing_visitors,
            "queue_abandons":    abandons,
            "conversion_rate":   conv,
            "top_zones":         top_zones,
            "zone_dwell":        zone_dwell,
            "event_summary":     event_summary,
            "total_events":      sum(event_summary.values()),
        })

    return results
