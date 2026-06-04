"""
POS summary — reads pos_transactions.jsonl and returns order-level analytics.
This is the source of truth for actual purchases (not camera-derived).
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

POS_FILE = os.getenv("POS_FILE", "../data/pos_transactions.jsonl")
POS_CSV  = os.getenv("POS_CSV",  "../data/Brigade_Bangalore_10_April_26 (1)bc6219c.csv")


def _load_pos_transactions() -> list[dict]:
    path = Path(POS_FILE)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _load_pos_csv() -> list[dict]:
    """Read raw CSV line-items for brand/category breakdown."""
    import csv
    path = Path(POS_CSV)
    if not path.exists():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def get_pos_summary(store_id: str) -> dict:
    txns = _load_pos_transactions()
    store_txns = [t for t in txns if t.get("store_id") == store_id]

    total_orders   = len(store_txns)
    total_revenue  = sum(t.get("basket_value_inr", 0) for t in store_txns)
    avg_basket     = round(total_revenue / total_orders, 2) if total_orders else 0

    # From raw CSV for brand breakdown
    rows = _load_pos_csv()
    store_rows = [r for r in rows if r.get("store_id") == store_id]

    # Brand revenue
    brand_rev: dict[str, float] = defaultdict(float)
    brand_qty: dict[str, int]   = defaultdict(int)
    cat_rev:   dict[str, float] = defaultdict(float)
    staff_rev: dict[str, float] = defaultdict(float)

    for r in store_rows:
        brand = r.get("brand_name", "Unknown")
        cat   = r.get("sub_category", "Unknown")
        sp    = r.get("salesperson_name", "Unknown").strip()
        try:
            amt = float(r.get("total_amount") or 0)
            qty = int(r.get("qty") or 0)
        except ValueError:
            amt, qty = 0, 0
        brand_rev[brand] += amt
        brand_qty[brand] += qty
        cat_rev[cat]     += amt
        staff_rev[sp]    += amt

    top_brands = sorted(
        [{"brand": b, "revenue": round(v, 2), "units": brand_qty[b]}
         for b, v in brand_rev.items() if b],
        key=lambda x: -x["revenue"]
    )[:8]

    top_categories = sorted(
        [{"category": c, "revenue": round(v, 2)}
         for c, v in cat_rev.items() if c],
        key=lambda x: -x["revenue"]
    )[:6]

    top_staff = sorted(
        [{"name": s, "revenue": round(v, 2)}
         for s, v in staff_rev.items()
         if s and s not in ("nan", "Unknown", "unknown", "")],
        key=lambda x: -x["revenue"]
    )[:6]

    # Unique named customers — count from JSONL transactions (one per order, reliable)
    unique_customers = len({
        t.get("customer_number")
        for t in store_txns
        if t.get("customer_number") and t.get("customer_number") not in ("1000000000", "", "nan")
    })

    # Derive date range from actual CSV data
    dates = sorted({
        r.get("order_date", "") for r in store_rows
        if r.get("order_date", "").strip()
    })
    date_label = dates[0] if len(dates) == 1 else (f"{dates[0]} – {dates[-1]}" if dates else "")

    # Derive store name from CSV (store_name column if present, else store_id)
    store_name_from_csv = next(
        (r.get("store_name", "").strip() for r in store_rows if r.get("store_name", "").strip()),
        store_id
    )

    return {
        "store_id": store_id,
        "store_name": store_name_from_csv,
        "date": date_label,
        "total_orders": total_orders,
        "total_revenue_inr": round(total_revenue, 2),
        "avg_basket_inr": avg_basket,
        "unique_named_customers": unique_customers,
        "top_brands": top_brands,
        "top_categories": top_categories,
        "top_staff_by_revenue": top_staff,
        "note": "Line-item CSV: 101 rows = multiple products per order. Grouped into 24 unique orders."
    }
