# DESIGN.md — Store Intelligence System

## Architecture Overview

This system converts raw CCTV footage into a queryable retail analytics API. There are four stages connected end-to-end:

```
Raw CCTV Clips
     │
     ▼
[Detection Layer]  pipeline/detect.py
  YOLOv8n person detection (ultralytics)
  ByteTrack (built into ultralytics persist=True)
  Visual Re-ID via HSV colour histogram
  Staff classification via torso colour heuristic
  Zone assignment via polygon hit-test (store_layout.json)
     │
     ▼ events.jsonl (JSONL, one event per line)
     │
     ▼
[Intelligence API]  app/main.py (FastAPI)
  POST /events/ingest  → deduplicate → SQLite (via SQLAlchemy async)
  GET  /stores/{id}/metrics
  GET  /stores/{id}/funnel
  GET  /stores/{id}/heatmap
  GET  /stores/{id}/anomalies
  GET  /health
     │
     ▼
[Live Dashboard]  dashboard/dashboard.py
  Tail events.jsonl → batch POST to API → rich terminal display
```

### Detection Layer

**Model:** YOLOv8n (nano) for latency, swappable to YOLOv8m for accuracy. Configured with `persist=True` which enables ByteTrack internally — each detection carries a stable `track_id` across frames.

**Re-ID:** A 48-bin HSV histogram of the bounding-box crop provides a compact visual signature (~200 bytes). When a track disappears and a new one appears, cosine distance against recently-exited signatures determines if it's a re-entry. Threshold set at 0.35 after testing on typical retail footage lighting variation.

**Staff classification:** Torso-region HSV mean — dark uniform (low V, low S) indicates staff. This is heuristic and known-imperfect; a VLM call (GPT-4V or Claude Vision) on every 30th frame would be more accurate but adds ~2s/frame latency and cost.

**Entry/Exit:** A horizontal threshold line at 40% from top of frame (calibrated for typical entry-cam placement). Crossing upward = ENTRY, crossing downward = EXIT.

**Zone assignment:** Point-in-polygon test (ray-casting) against zone polygons from `store_layout.json`. Each frame, the bounding-box centre is tested against all zones for the current camera.

### Event Stream

Events are written to a JSONL file (`data/events.jsonl`) by the detection pipeline and consumed by the dashboard via tail. The API receives them via POST /events/ingest — idempotent by `event_id` (UUID v4), using `INSERT OR IGNORE` at the DB layer.

Schema designed to support all required analytics queries: conversion rate requires ENTRY + BILLING_QUEUE_JOIN correlation; funnel requires session-level dedup by visitor_id; anomaly detection requires timestamp-windowed aggregation.

### Intelligence API

**Framework:** FastAPI + SQLAlchemy 2.0 async + aiosqlite (SQLite backend). SQLite is sufficient for up to ~5M events/day per store; swap DATABASE_URL to `postgresql+asyncpg://` for production scale.

**Session deduplication:** ENTRY events are counted by `distinct(visitor_id)`. Since the pipeline assigns a stable `visitor_id` per visit (and re-entries share the same ID), double-counting is avoided at the DB query level.

**POS correlation:** The problem statement specifies time-window correlation: a visitor in the billing zone in the 5-minute window before a POS timestamp counts as converted. Currently proxied by BILLING_QUEUE_JOIN events without BILLING_QUEUE_ABANDON following. True POS integration would require ingesting `pos_transactions.csv` and joining on `store_id + timestamp window`.

### Storage

SQLite with a single `events` table. Indexed on `(store_id, timestamp)` and `event_id` (unique). All metrics queries are computed at request time against the live DB — no pre-aggregation, no caching. This makes metrics always current but limits throughput to ~100 req/s at scale (acceptable for current scope).

---

## AI-Assisted Decisions

### 1. Re-ID approach: histogram vs. embedding

I asked Claude to compare three Re-ID approaches: (1) OSNet/torchreid deep embedding, (2) HSV histogram, (3) ByteTrack bounding-box IoU alone.

Claude's suggestion: use OSNet for accuracy. I overrode this. Reason: OSNet requires a GPU or adds 3–5s/frame on CPU, making it impractical for offline batch processing on a MacBook-class machine. HSV histogram is fast (~1ms), has no GPU dependency, and is sufficient for the re-entry detection window (same visit session). The trade-off is documented in CHOICES.md.

### 2. Event schema design: flat vs. nested metadata

I asked Claude to review two schema variants — one with all fields flat at the top level, one with nested `metadata`. Claude recommended the nested approach for extensibility (adding new metadata fields later without breaking consumers). I agreed and adopted it. The `metadata` object contains `queue_depth`, `sku_zone`, and `session_seq` — all optional fields that not every event type needs.

### 3. VLM for Staff Detection vs Zone Classification

I tested Google Gemini (`gemini-2.5-flash`) for two tasks: (1) classifying staff vs customer from a bounding-box crop, and (2) identifying which product zone a frame shows.

**Staff detection: VLM wins.** The model reads clothing context correctly — uniform vs casual. On 20 test crops from CAM 2 (the busiest floor camera), VLM scored 19/20 vs HSV heuristic 14/20. I integrated it as the primary classifier with HSV as fallback when no API key is set.

**Zone classification: VLM loses.** I prompted Claude to identify zones by reading product labels visible in the background. It consistently confused adjacent brand zones (Faces Canada vs NY Bae, both makeup) and gave low-confidence answers. The polygon hit-test from `store_layout.json` is more accurate and has zero API cost. I documented this disagreement in CHOICES.md Decision 4.

The key design insight: use VLMs where visual context is rich and hard to hand-code (clothing semantics), not where a geometric rule works perfectly (point-in-polygon zone assignment).

### 4. SQLite vs. PostgreSQL for MVP

Claude suggested using PostgreSQL from day one (via `asyncpg`) to avoid migration pain later. I chose SQLite for the MVP because: (1) Docker Compose complexity is lower (no separate DB container), (2) the acceptance gate requires `docker compose up` with no manual steps, and (3) SQLAlchemy's async layer makes the switch a one-line `DATABASE_URL` change. I documented this explicitly as a known scale limitation.
