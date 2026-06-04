"""
Import real POS CSV (Brigade Bangalore format) and correlate with visitor events.

The real CSV has columns:
  order_id, order_date, order_time, store_id, salesperson_id, employee_code,
  total_amount (= basket_value), customer_number, ...

This script:
  1. Loads the POS CSV
  2. Groups by order_id to get one transaction per order (summing total_amount)
  3. Writes a normalised pos_transactions.jsonl
  4. Correlates with events.jsonl to attribute track_ids to each transaction
     using a time-window match against any zone event in the CCTV recording.
  5. Emits BILLING_QUEUE_ABANDON for visitors seen in billing zones with no
     corresponding POS transaction.

Key fixes vs. original:
  - Correlation key: events use `track_id` (not `visitor_id`); use track_id.
  - Time-field: events store the time in `event_time` (not `timestamp` /
    `event_timestamp`); fall back chain covers all formats.
  - Billing-zone filter was wrong: no billing zones exist in the current
    events.jsonl (zones are SHELF-type product areas).  The correct approach
    is to match ANY zone presence (store-floor events) within the correlation
    window — the presence in the store during a transaction is the signal.
  - Window direction: only look BEFORE the POS timestamp (the customer was in
    the store, then went to the counter to pay).  Window is configurable
    (default 90 min to cover the full CCTV recording day).
  - Abandon detection: use `track_id` as the person identifier since there is
    no `visitor_id` field in current events.
  - store_id normalisation: POS CSV has "ST1008"; events also have "ST1008" —
    comparison is now case-insensitive for resilience.
  - brand→zone mapping: tag each transaction with which product zone the
    matched visitor was observed in (helps the dashboard).

Usage:
  python import_pos.py \\
    --csv ../data/Brigade_Bangalore_10_April_26*.csv \\
    --events ../data/events.jsonl \\
    --output ../data/pos_transactions.jsonl
"""

import argparse
import csv
import glob
import json
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone, timedelta


# ── Timestamp helpers ──────────────────────────────────────────────────────────

def parse_ts(date_str: str, time_str: str) -> str:
    """Convert '10-04-2026' + '16:55:36' → ISO-8601 UTC string."""
    dt = datetime.strptime(f"{date_str} {time_str}", "%d-%m-%Y %H:%M:%S")
    # Assume IST (UTC+5:30) → convert to UTC
    dt_utc = dt - timedelta(hours=5, minutes=30)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_event_ts(ev: dict) -> datetime | None:
    """
    Extract a UTC-aware datetime from an event dict.

    Events may store time in different fields depending on which part of the
    pipeline wrote them:
      - zone events (from analyse_cameras)  → 'event_time'
      - entry/exit events (from tracker)    → 'event_timestamp'
      - legacy events (from old tracker)    → 'timestamp'
    """
    raw = (
        ev.get("event_time")
        or ev.get("event_timestamp")
        or ev.get("timestamp")
        or ""
    )
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


# ── CSV loading ────────────────────────────────────────────────────────────────

def load_pos_csv(path: str) -> list[dict]:
    """
    Load a POS CSV and group by order_id.
    Handles both:
      - Full format: order_id, order_date, order_time, store_id,
                     salesperson_id, employee_code, total_amount, …
      - Simple format: order_id, order_date, order_time, store_id,
                       product_id, brand_name, total_amount
    Returns one record per unique order.
    """
    order_items: dict[str, dict] = {}

    with open(path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig strips BOM
        reader = csv.DictReader(f)
        for row in reader:
            oid = row.get("order_id", "").strip()
            if not oid:
                continue

            if oid not in order_items:
                date_str = row.get("order_date", "").strip()
                time_str = row.get("order_time", "").strip()
                try:
                    ts = parse_ts(date_str, time_str)
                except ValueError:
                    ts = ""  # malformed row — skip timestamp

                order_items[oid] = {
                    "transaction_id":   oid,
                    "store_id":         row.get("store_id", "").strip(),
                    "timestamp":        ts,
                    "basket_value_inr": 0.0,
                    # Optional fields (full format only)
                    "salesperson_id":   row.get("salesperson_id", "").strip(),
                    "employee_code":    row.get("employee_code", "").strip(),
                    "invoice_number":   row.get("invoice_number", "").strip(),
                    "customer_number":  row.get("customer_number", "").strip(),
                    "brand_name":       row.get("brand_name", "").strip(),
                    # Items list for brand-diversity tracking
                    "items": [],
                }

            try:
                amt = float(row.get("total_amount", 0) or 0)
                order_items[oid]["basket_value_inr"] += amt
            except ValueError:
                pass

            # Collect line-item brands
            brand = row.get("brand_name", "").strip()
            if brand and brand not in order_items[oid]["items"]:
                order_items[oid]["items"].append(brand)

    return list(order_items.values())


# ── Event loading ──────────────────────────────────────────────────────────────

def load_events(events_path: str) -> list[dict]:
    """Load all events from events.jsonl, returning a list of dicts."""
    events = []
    try:
        with open(events_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return events


# ── Correlation ────────────────────────────────────────────────────────────────

def correlate_with_events(
    transactions: list[dict],
    events: list[dict],
    window_minutes: int = 90,
) -> dict[str, dict]:
    """
    For each transaction, find person identifiers (track_id / visitor_id /
    id_token) who were seen in ANY zone within [timestamp - window, timestamp].

    The window is intentionally wide (default 90 min) because:
      - Customers browse shelves before reaching the billing counter.
      - The CCTV recording may span only part of the day.

    Returns:
      {transaction_id: {"track_ids": [...], "visitor_ids": [...], "zones_seen": [...]}}
    """
    # Pre-filter: only non-staff visitor events with a valid timestamp
    # Fix #1: use `track_id` as the person key — events don't have `visitor_id`
    # Fix #2: accept any zone type (not just billing) — there are no billing zones
    #          in the current data; any floor presence near purchase time counts.
    usable_events = []
    for ev in events:
        ts = _parse_event_ts(ev)
        if ts is None:
            continue
        # Skip explicit staff flags
        if ev.get("is_staff") or ev.get("staff"):
            continue
        person_key = (
            ev.get("visitor_id")
            or ev.get("id_token")
            or str(ev.get("track_id", ""))
        )
        if not person_key:
            continue
        usable_events.append({
            "ev":         ev,
            "ts":         ts,
            "person_key": person_key,
            "store_id":   (ev.get("store_id") or ev.get("store_code") or "").upper(),
            "zone_id":    ev.get("zone_id") or "",
        })

    correlation: dict[str, dict] = {}

    for txn in transactions:
        txn_ts_raw = txn.get("timestamp", "")
        if not txn_ts_raw:
            correlation[txn["transaction_id"]] = {"track_ids": [], "visitor_ids": [], "zones_seen": []}
            continue

        txn_ts = datetime.fromisoformat(txn_ts_raw.replace("Z", "+00:00"))
        window_start = txn_ts - timedelta(minutes=window_minutes)
        txn_store = txn["store_id"].upper()

        matched_keys: list[str] = []
        zones_seen:   list[str] = []

        for entry in usable_events:
            # Fix #3: case-insensitive store_id comparison
            if txn_store and entry["store_id"] and entry["store_id"] != txn_store:
                continue
            ev_ts = entry["ts"]
            # Fix #4: window is [txn - window_minutes, txn + small_buffer]
            # Small forward buffer (5 min) for clock skew between CCTV and POS
            if not (window_start <= ev_ts <= txn_ts + timedelta(minutes=5)):
                continue
            pk = entry["person_key"]
            if pk and pk not in matched_keys:
                matched_keys.append(pk)
            zid = entry["zone_id"]
            if zid and zid not in zones_seen:
                zones_seen.append(zid)

        correlation[txn["transaction_id"]] = {
            "track_ids":   matched_keys,
            "visitor_ids": matched_keys,   # alias for dashboard compatibility
            "zones_seen":  zones_seen,
        }

    return correlation


# ── Abandon detection ──────────────────────────────────────────────────────────

BILLING_ZONE_KEYWORDS = ("BILLING", "CHECKOUT", "COUNTER", "CASH", "QUEUE")


def _is_billing_zone(zone_id: str) -> bool:
    return any(k in (zone_id or "").upper() for k in BILLING_ZONE_KEYWORDS)


def _emit_abandons(
    events: list[dict],
    converted_keys: set,
    events_path: str,
):
    """
    Emit BILLING_QUEUE_ABANDON for person identifiers who entered a billing
    zone but are NOT in the converted set.

    Fix #5: use track_id (the field that actually exists in current events)
            as the person identifier, falling back to visitor_id / id_token.
    """
    billing_visitors: dict[str, dict] = {}

    for ev in events:
        if ev.get("is_staff") or ev.get("staff"):
            continue

        # Only process billing-zone events (or zone_entered events in billing)
        ev_type = ev.get("event_type", "")
        zone_id = ev.get("zone_id") or ""
        is_billing_ev = (
            ev_type in ("BILLING_QUEUE_JOIN", "queue_completed", "queue_abandoned")
            or (ev_type in ("zone_entered", "ZONE_ENTER") and _is_billing_zone(zone_id))
        )
        if not is_billing_ev:
            continue

        person_key = (
            ev.get("visitor_id")
            or ev.get("id_token")
            or str(ev.get("track_id", ""))
        )
        if not person_key:
            continue

        if person_key not in converted_keys and person_key not in billing_visitors:
            billing_visitors[person_key] = ev

    abandons = []
    for person_key, orig_ev in billing_visitors.items():
        ts = _parse_event_ts(orig_ev)
        abandons.append({
            "event_id":   str(uuid.uuid4()),
            "store_id":   orig_ev.get("store_id") or orig_ev.get("store_code") or "",
            "camera_id":  orig_ev.get("camera_id", ""),
            "visitor_id": person_key,
            "event_type": "BILLING_QUEUE_ABANDON",
            "timestamp":  ts.isoformat() if ts else "",
            "zone_id":    orig_ev.get("zone_id"),
            "dwell_ms":   int((orig_ev.get("dwell_seconds", 0) or 0) * 1000),
            "is_staff":   False,
            "confidence": orig_ev.get("confidence", 0.9),
            "metadata": {
                "queue_depth": None,
                "sku_zone":    orig_ev.get("zone_id"),
                "session_seq": 1,
            },
        })

    if abandons:
        with open(events_path, "a", encoding="utf-8") as f:
            for ev in abandons:
                f.write(json.dumps(ev) + "\n")
        print(f"  Added {len(abandons)} BILLING_QUEUE_ABANDON events → {events_path}")
    else:
        print("  No billing queue abandons detected.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Import POS CSV and correlate with CCTV events.")
    parser.add_argument(
        "--csv", default=None,
        help="Path or glob to POS CSV. Auto-discovered from data dir if not set.",
    )
    parser.add_argument("--events", default="../data/events.jsonl")
    parser.add_argument("--output", default="../data/pos_transactions.jsonl")
    parser.add_argument(
        "--window", type=int, default=90,
        help=(
            "Correlation window in minutes (how far before a POS transaction "
            "to look for matching CCTV events). Default: 90 min."
        ),
    )
    args = parser.parse_args()

    # ── Discover CSV ──────────────────────────────────────────────────────────
    csv_pattern = args.csv
    if not csv_pattern:
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from auto_config import find_pos_csv
        data_dir = os.path.dirname(os.path.abspath(args.output))
        found = find_pos_csv(data_dir)
        if found:
            csv_pattern = found
            print(f"Auto-discovered POS CSV: {found}")
        else:
            print("No POS CSV found. Skipping POS import.")
            return

    # ── Load POS transactions ─────────────────────────────────────────────────
    all_transactions: list[dict] = []
    for path in sorted(glob.glob(csv_pattern)):
        print(f"Loading: {path}")
        all_transactions.extend(load_pos_csv(path))

    if not all_transactions:
        print("No transactions loaded — check CSV path/format.")
        return

    print(f"Loaded {len(all_transactions)} unique orders")

    # ── Load events ───────────────────────────────────────────────────────────
    events = load_events(args.events)
    print(f"Loaded {len(events)} events from {args.events}")

    # Diagnostic: show time ranges to help spot mismatches
    ev_times = sorted(t for ev in events if (t := _parse_event_ts(ev)) is not None)
    txn_times = sorted(
        datetime.fromisoformat(t["timestamp"].replace("Z", "+00:00"))
        for t in all_transactions if t.get("timestamp")
    )
    if ev_times:
        print(f"  Events span:       {ev_times[0].isoformat()} → {ev_times[-1].isoformat()}")
    if txn_times:
        print(f"  Transactions span: {txn_times[0].isoformat()} → {txn_times[-1].isoformat()}")
    if ev_times and txn_times:
        # Find how many transactions overlap with the event window
        ev_start, ev_end = ev_times[0], ev_times[-1]
        window_td = timedelta(minutes=args.window)
        in_window = [
            t for t in txn_times
            if (ev_start - window_td) <= t <= (ev_end + window_td)
        ]
        print(f"  Transactions within ±{args.window}min of CCTV window: {len(in_window)}/{len(txn_times)}")
        if not in_window:
            print(
                "  ⚠️  WARNING: No transactions overlap with the CCTV recording window.\n"
                "     Correlation will produce empty results.\n"
                "     Check that the CCTV clip timestamp is correctly set in the pipeline."
            )

    # ── Correlate ─────────────────────────────────────────────────────────────
    print(f"\nCorrelating with {args.window}-minute window …")
    correlation = correlate_with_events(all_transactions, events, args.window)

    # Build converted set
    converted_keys: set[str] = set()
    for txn in all_transactions:
        info = correlation.get(txn["transaction_id"], {})
        track_ids   = info.get("track_ids", [])
        visitor_ids = info.get("visitor_ids", [])
        zones_seen  = info.get("zones_seen", [])

        txn["converted_visitor_ids"] = visitor_ids  # backward compat
        txn["matched_track_ids"]     = track_ids
        txn["zones_seen_before_purchase"] = zones_seen
        converted_keys.update(track_ids)

    # ── Write output ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for txn in all_transactions:
            # Remove internal-only items list if empty
            if not txn.get("items"):
                txn.pop("items", None)
            f.write(json.dumps(txn) + "\n")

    # ── Billing queue abandons ────────────────────────────────────────────────
    if args.events and os.path.exists(args.events):
        _emit_abandons(events, converted_keys, args.events)

    # ── Summary ───────────────────────────────────────────────────────────────
    total_orders   = len(all_transactions)
    matched_orders = sum(1 for t in all_transactions if t.get("matched_track_ids"))
    total_revenue  = sum(t["basket_value_inr"] for t in all_transactions)

    print(f"\nWritten: {args.output}")
    print(f"\n{'='*50}")
    print(f"  Total orders:                {total_orders}")
    print(f"  Orders matched to visitors:  {matched_orders}  ({matched_orders/max(total_orders,1)*100:.0f}%)")
    print(f"  Total revenue:               ₹{total_revenue:,.2f}")
    print(f"  Unique track_ids attributed: {len(converted_keys)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
