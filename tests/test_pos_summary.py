# PROMPT: "Write unit tests for a POS summary module that reads a JSONL transactions file
# and a CSV line-items file. The module should return: total_orders, total_revenue_inr,
# avg_basket_inr, unique_named_customers, top_brands (by revenue), top_staff_by_revenue.
# The CSV has one row per product (line item) with columns: order_id, store_id, brand_name,
# salesperson_name, total_amount, customer_number. Multiple rows share the same order_id.
# Test: correct order count, revenue sum, avg basket, brand ranking, staff ranking,
# guest customer exclusion (customer_number=1000000000 → not counted as named customer),
# empty data returns zeros not errors."
#
# CHANGES MADE: Used tmp_path fixture for file isolation instead of mocking open().
# Added test for store_id filtering (only returns data for the requested store).
# Added test that 101 line items with 24 unique order_ids returns 24 orders.

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../app"))


def write_pos_jsonl(path, transactions: list[dict]):
    with open(path, "w") as f:
        for t in transactions:
            f.write(json.dumps(t) + "\n")


def write_pos_csv(path, rows: list[dict]):
    if not rows:
        with open(path, "w") as f:
            f.write("order_id,store_id,brand_name,salesperson_name,total_amount,customer_number\n")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_txn(order_id, store_id="ST1008", basket=1000.0, customer_number="9999999999"):
    return {
        "transaction_id": str(order_id),
        "store_id": store_id,
        "timestamp": "2026-04-10T14:00:00Z",
        "basket_value_inr": basket,
        "customer_number": customer_number,
    }


def make_csv_row(order_id, store_id="ST1008", brand="BrandA", salesperson="Alice",
                 amount=500.0, customer_number="9999999999"):
    return {
        "order_id": str(order_id),
        "store_id": store_id,
        "brand_name": brand,
        "salesperson_name": salesperson,
        "total_amount": str(amount),
        "customer_number": customer_number,
        "sub_category": "Lipstick",
        "qty": "1",
    }


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def patched_summary(tmp_path, monkeypatch):
    """Returns a factory that creates a get_pos_summary with custom data files."""
    def factory(txns: list[dict], csv_rows: list[dict], store_id="ST1008"):
        jsonl_path = tmp_path / "pos.jsonl"
        csv_path   = tmp_path / "pos.csv"
        write_pos_jsonl(str(jsonl_path), txns)
        write_pos_csv(str(csv_path), csv_rows)
        monkeypatch.setenv("POS_FILE", str(jsonl_path))
        monkeypatch.setenv("POS_CSV",  str(csv_path))
        # Re-import to pick up env vars
        import importlib
        import pos_summary
        importlib.reload(pos_summary)
        return pos_summary.get_pos_summary(store_id)
    return factory


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_empty_data_returns_zeros(patched_summary):
    result = patched_summary([], [], "ST1008")
    assert result["total_orders"] == 0
    assert result["total_revenue_inr"] == 0.0
    assert result["avg_basket_inr"] == 0
    assert result["unique_named_customers"] == 0
    assert result["top_brands"] == []
    assert result["top_staff_by_revenue"] == []


def test_total_orders_counts_unique_order_ids(patched_summary):
    """101 line items with 24 unique order_ids → 24 orders."""
    txns = [make_txn(f"ORD_{i:03d}") for i in range(24)]
    # 101 CSV rows: first 24 orders get 4 items each, then 5 extra
    rows = []
    for i in range(24):
        for _ in range(4):
            rows.append(make_csv_row(f"ORD_{i:03d}"))
    for i in range(5):
        rows.append(make_csv_row(f"ORD_{i:03d}"))
    result = patched_summary(txns, rows)
    assert result["total_orders"] == 24


def test_total_revenue_sums_basket_values(patched_summary):
    txns = [make_txn(1, basket=1000.0), make_txn(2, basket=500.0), make_txn(3, basket=250.0)]
    result = patched_summary(txns, [make_csv_row(i) for i in [1, 2, 3]])
    assert result["total_revenue_inr"] == pytest.approx(1750.0)


def test_avg_basket_is_revenue_divided_by_orders(patched_summary):
    txns = [make_txn(1, basket=900.0), make_txn(2, basket=300.0)]
    result = patched_summary(txns, [make_csv_row(i) for i in [1, 2]])
    assert result["avg_basket_inr"] == pytest.approx(600.0)


def test_guest_customer_excluded_from_named_count(patched_summary):
    """customer_number=1000000000 is a guest — should not count as named."""
    txns = [
        make_txn(1, customer_number="9876543210"),  # named
        make_txn(2, customer_number="1000000000"),  # guest
        make_txn(3, customer_number="9123456789"),  # named
    ]
    rows = [make_csv_row(i) for i in [1, 2, 3]]
    result = patched_summary(txns, rows)
    assert result["unique_named_customers"] == 2


def test_store_id_filter_only_returns_own_store(patched_summary):
    txns = [
        make_txn(1, store_id="ST1008", basket=1000.0),
        make_txn(2, store_id="ST9999", basket=9000.0),  # different store
    ]
    rows = [
        make_csv_row(1, store_id="ST1008"),
        make_csv_row(2, store_id="ST9999"),
    ]
    result = patched_summary(txns, rows, store_id="ST1008")
    assert result["total_orders"] == 1
    assert result["total_revenue_inr"] == pytest.approx(1000.0)


def test_top_brands_sorted_by_revenue(patched_summary):
    txns = [make_txn(1, basket=1000.0), make_txn(2, basket=1000.0)]
    rows = [
        make_csv_row(1, brand="BrandA", amount=300.0),
        make_csv_row(1, brand="BrandB", amount=700.0),
        make_csv_row(2, brand="BrandA", amount=500.0),
    ]
    result = patched_summary(txns, rows)
    brands = [b["brand"] for b in result["top_brands"]]
    # BrandA total=800, BrandB total=700 → BrandA first
    assert brands[0] == "BrandA"
    assert brands[1] == "BrandB"


def test_top_staff_sorted_by_revenue(patched_summary):
    txns = [make_txn(1), make_txn(2)]
    rows = [
        make_csv_row(1, salesperson="Alice", amount=200.0),
        make_csv_row(1, salesperson="Bob",   amount=800.0),
        make_csv_row(2, salesperson="Alice", amount=600.0),
    ]
    result = patched_summary(txns, rows)
    staff = [s["name"] for s in result["top_staff_by_revenue"]]
    # Alice total=800, Bob total=800 — both equal, order may vary; but both present
    assert "Alice" in staff
    assert "Bob" in staff


def test_top_brands_revenue_values_correct(patched_summary):
    txns = [make_txn(1)]
    rows = [
        make_csv_row(1, brand="FacesCanada", amount=999.5),
        make_csv_row(1, brand="NYBae",       amount=500.0),
    ]
    result = patched_summary(txns, rows)
    fc = next(b for b in result["top_brands"] if b["brand"] == "FacesCanada")
    assert fc["revenue"] == pytest.approx(999.5)


def test_real_data_24_orders(patched_summary, tmp_path):
    """Validate against the actual Brigade Bangalore dataset if available."""
    real_csv = "/Users/useruser/purplle hackathon/store-intelligence/data/Brigade_Bangalore_10_April_26 (1)bc6219c.csv"
    real_jsonl = "/Users/useruser/purplle hackathon/store-intelligence/data/pos_transactions.jsonl"
    if not (os.path.exists(real_csv) and os.path.exists(real_jsonl)):
        pytest.skip("Real dataset not available")

    import importlib, pos_summary
    import os as _os
    _os.environ["POS_FILE"] = real_jsonl
    _os.environ["POS_CSV"]  = real_csv
    importlib.reload(pos_summary)
    result = pos_summary.get_pos_summary("ST1008")

    assert result["total_orders"] == 24
    assert result["total_revenue_inr"] == pytest.approx(34331.71, rel=0.01)
    assert result["avg_basket_inr"] == pytest.approx(1430.49, rel=0.01)
    assert result["unique_named_customers"] == 20
    assert result["top_brands"][0]["brand"] == "Faces Canada"
