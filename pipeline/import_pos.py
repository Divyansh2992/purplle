"""
Import real POS CSV (Brigade Bangalore format) and correlate with visitor events.

The real CSV has columns:
  order_id, order_date, order_time, store_id, salesperson_id, employee_code,
  total_amount (= basket_value), customer_number, ...

This script:
  1. Loads the POS CSV
  2. Groups by order_id to get one transaction per order (summing total_amount)
  3. Writes a normalised pos_transactions.jsonl
  4. Optionally correlates with events.jsonl to mark BILLING_QUEUE_ABANDON
     (visitors in billing zone in 5-min window before transaction = converted)

Usage:
  python import_pos.py \
    --csv ../data/Brigade_Bangalore_10_April_26*.csv \
    --events ../data/events.jsonl \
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


def parse_ts(date_str: str, time_str: str) -> str:
    """Convert '10-04-2026' + '16:55:36' → ISO-8601 UTC string."""
    dt = datetime.strptime(f"{date_str} {time_str}", "%d-%m-%Y %H:%M:%S")
    # Assume IST (UTC+5:30) → convert to UTC
    dt_utc = dt - timedelta(hours=5, minutes=30)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_pos_csv(path: str) -> list[dict]:
    """
    Load a POS CSV and group by order_id.
    Handles both:
      - Full format: order_id, order_date, order_time, store_id, salesperson_id, ...
      - Simple format: order_id, order_date, order_time, store_id, product_id, brand_name, total_amount
    Returns one record per unique order.
    """
    order_items: dict[str, dict] = {}

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            oid = row.get("order_id", "").strip()
            if not oid:
                continue

            if oid not in order_items:
                order_items[oid] = {
                    "transaction_id":   oid,
                    "store_id":         row.get("store_id", "").strip(),
                    "timestamp":        parse_ts(
                                            row.get("order_date", "").strip(),
                                            row.get("order_time", "").strip(),
                                        ),
                    "basket_value_inr": 0.0,
                    # Optional fields (full format only)
                    "salesperson_id":   row.get("salesperson_id", "").strip(),
                    "employee_code":    row.get("employee_code", "").strip(),
                    "invoice_number":   row.get("invoice_number", "").strip(),
                    "customer_number":  row.get("customer_number", "").strip(),
                    "brand_name":       row.get("brand_name", "").strip(),
                }

            try:
                order_items[oid]["basket_value_inr"] += float(row.get("total_amount", 0) or 0)
            except ValueError:
                pass

    return list(order_items.values())


def correlate_with_events(
    transactions: list[dict],
    events_path: str,
    window_minutes: int = 5,
) -> dict[str, list[str]]:
    """
    For each transaction, find visitor_ids who were in the billing zone
    within [timestamp - window, timestamp].
    Returns: {transaction_id: [visitor_id, ...]}
    """
    # Load all billing-zone events
    billing_events = []
    try:
        with open(events_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("is_staff"):
                    continue
                zone = ev.get("zone_id", "") or ""
                if any(k in zone.upper() for k in ("BILLING", "CHECKOUT", "COUNTER", "CASH")):
                    billing_events.append(ev)
    except FileNotFoundError:
        return {}

    correlation: dict[str, list[str]] = {}
    for txn in transactions:
        txn_ts = datetime.fromisoformat(txn["timestamp"].replace("Z", "+00:00"))
        window_start = txn_ts - timedelta(minutes=window_minutes)
        store_id = txn["store_id"]

        matched = []
        for ev in billing_events:
            if ev.get("store_id") != store_id:
                continue
            # New schema uses event_timestamp, old uses timestamp
            raw_ts = ev.get("event_timestamp") or ev.get("timestamp") or ev.get("event_time") or ""
            if not raw_ts:
                continue
            ev_ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if window_start <= ev_ts <= txn_ts:
                vid = ev.get("visitor_id")
                if vid and vid not in matched:
                    matched.append(vid)

        correlation[txn["transaction_id"]] = matched

    return correlation


def _emit_abandons(events_path: str, converted_visitors: set, output_path: str):
    """
    Emit BILLING_QUEUE_ABANDON for visitors who joined the billing queue
    but are NOT in the converted set (no matching POS transaction).
    Appends to the main events.jsonl file.
    """
    billing_visitors = {}
    with open(events_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if (ev.get("event_type") == "BILLING_QUEUE_JOIN"
                    and not ev.get("is_staff")
                    and ev.get("visitor_id") not in converted_visitors):
                vid = ev["visitor_id"]
                if vid not in billing_visitors:
                    billing_visitors[vid] = ev

    abandons = []
    for vid, orig_ev in billing_visitors.items():
        abandons.append({
            "event_id": str(uuid.uuid4()),
            "store_id": orig_ev["store_id"],
            "camera_id": orig_ev["camera_id"],
            "visitor_id": vid,
            "event_type": "BILLING_QUEUE_ABANDON",
            "timestamp": orig_ev["timestamp"],
            "zone_id": orig_ev.get("zone_id"),
            "dwell_ms": orig_ev.get("dwell_ms", 0),
            "is_staff": False,
            "confidence": orig_ev.get("confidence", 0.9),
            "metadata": {"queue_depth": None, "sku_zone": orig_ev.get("zone_id"), "session_seq": 1},
        })

    if abandons:
        with open(events_path, "a") as f:
            for ev in abandons:
                f.write(json.dumps(ev) + "\n")
        print(f"  Added {len(abandons)} BILLING_QUEUE_ABANDON events to {events_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Path or glob to POS CSV. Auto-discovered from --data if not set.")
    parser.add_argument("--events", default="../data/events.jsonl")
    parser.add_argument("--output", default="../data/pos_transactions.jsonl")
    parser.add_argument("--window", type=int, default=20, help="Correlation window in minutes")
    args = parser.parse_args()

    # Auto-discover CSV if not explicitly provided
    csv_pattern = args.csv
    if not csv_pattern:
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from auto_config import find_pos_csv
        data_dir = os.path.dirname(args.output)
        found = find_pos_csv(data_dir)
        if found:
            csv_pattern = found
            print(f"Auto-discovered POS CSV: {found}")
        else:
            print("No POS CSV found. Skipping POS import.")
            return

    all_transactions = []
    for path in glob.glob(csv_pattern):
        print(f"Loading: {path}")
        all_transactions.extend(load_pos_csv(path))

    print(f"Loaded {len(all_transactions)} unique orders")

    # Correlate with visitor events
    correlation = correlate_with_events(all_transactions, args.events, args.window)

    # Build set of converted visitor_ids (were in billing within window of a purchase)
    converted_visitors = set()
    for txn in all_transactions:
        matched = correlation.get(txn["transaction_id"], [])
        txn["converted_visitor_ids"] = matched
        converted_visitors.update(matched)

    with open(args.output, "w") as f:
        for txn in all_transactions:
            f.write(json.dumps(txn) + "\n")

    # Emit BILLING_QUEUE_ABANDON events for visitors in billing NOT followed by a purchase
    if args.events and os.path.exists(args.events):
        _emit_abandons(args.events, converted_visitors, args.output.replace("pos_transactions", "abandon_events"))

    print(f"Written: {args.output}")

    # Summary
    total_orders = len(all_transactions)
    matched_orders = sum(1 for t in all_transactions if t.get("converted_visitor_ids"))
    total_revenue = sum(t["basket_value_inr"] for t in all_transactions)
    print(f"\nSummary:")
    print(f"  Total orders:    {total_orders}")
    print(f"  Matched to visitors: {matched_orders}")
    print(f"  Total revenue:   ₹{total_revenue:,.2f}")


if __name__ == "__main__":
    main()
