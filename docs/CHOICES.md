# CHOICES.md — Key Engineering Decisions

## Decision 1: Detection Model — YOLOv8n + ByteTrack

### Options Considered

| Option | Accuracy | Speed (CPU) | Re-ID Built-in | Complexity |
|--------|----------|-------------|----------------|------------|
| YOLOv8n + ByteTrack | Good | ~8 fps @ 1080p | Via persist=True | Low |
| YOLOv8m + DeepSORT | Better | ~3 fps @ 1080p | Yes (appearance) | Medium |
| RT-DETR + StrongSORT | Best | ~1.5 fps @ 1080p | Yes (OSNet) | High |
| MediaPipe Pose | Pose-only | ~15 fps | No | Low |

### What AI Suggested

Claude recommended YOLOv8m + DeepSORT as the balance of accuracy and tracking quality, citing DeepSORT's appearance-based Re-ID as important for handling the re-entry edge case. It also noted that RT-DETR has better accuracy on partially occluded objects (relevant to the billing queue scenario).

### What I Chose and Why

YOLOv8n + ByteTrack (via ultralytics `persist=True`).

**Reasoning:**
- ByteTrack is embedded in ultralytics — zero additional dependency.
- YOLOv8n processes 1080p at ~8fps on CPU, sufficient for 15fps input with frame-skipping.
- Re-ID for the re-entry edge case is handled separately by HSV histogram comparison (not ByteTrack), so DeepSORT's appearance model is redundant.
- The nano model's lower accuracy on occlusion is partially compensated by confidence thresholding: events are emitted at confidence ≥ 0.3 rather than suppressed, and the `confidence` field is exposed in the schema so downstream consumers can filter if needed.

**Known trade-off:** Group entry detection (3 people entering simultaneously) is harder with YOLOv8n because bounding boxes may merge at distance. YOLOv8m with its better small-object detection would handle this better. For a production deployment, I would run YOLOv8m on GPU hardware.

---

## Decision 2: Event Schema Design

### Options Considered

**Option A — Flat schema:** All fields at top level.
```json
{"event_id": "...", "zone_id": "...", "queue_depth": 3, "session_seq": 5}
```

**Option B — Nested metadata:** Core fields flat, optional contextual data in `metadata`.
```json
{"event_id": "...", "zone_id": "...", "metadata": {"queue_depth": 3, "session_seq": 5}}
```

**Option C — Event-type-specific schemas:** Different schema per event_type (ENTRY schema, BILLING_QUEUE_JOIN schema, etc.)

### What AI Suggested

Claude suggested Option B (nested metadata), reasoning that `queue_depth` is only relevant for billing events and `sku_zone` only for floor events — putting them at the top level creates noise and nullable fields for most event types. It also pointed out that Option C would require consumers to branch on `event_type` before parsing, increasing integration complexity.

### What I Chose and Why

Option B. I agreed with Claude's reasoning. The `metadata` envelope provides:
- Clean separation between required core fields and optional context
- Forward compatibility — new metadata fields don't break consumers using the current schema
- Alignment with the `sample_events.jsonl` format provided in the challenge

One thing I disagreed with Claude on: it suggested making `metadata` fully dynamic (any key-value). I kept it typed (Pydantic model) because untyped metadata is a schema validation black hole — the API would accept anything and errors would surface only in analytics queries rather than at ingest time.

---

## Decision 3: API Architecture — Real-Time Queries vs. Pre-Aggregated Cache

### Options Considered

**Option A — Query live DB on every request:** All metrics computed at request time from raw events table.

**Option B — Materialized views / background aggregation:** A background worker pre-computes `metrics` table, refreshed every 60s. API reads from pre-computed view.

**Option C — Redis cache with TTL:** Metrics cached in Redis with 30s TTL; cache-aside pattern.

### What AI Suggested

Claude recommended Option B for the `/metrics` endpoint, citing that counting `distinct(visitor_id)` with joins across large event tables becomes slow at 40 stores × high traffic. It suggested a 60-second refresh window, which would make the metrics "near real-time" rather than live. It also suggested Option C (Redis) as an alternative with lower implementation complexity.

### What I Chose and Why

Option A (live queries) for the MVP.

**Reasoning:**
- The acceptance gate requires `/stores/ST1008/metrics` to return a valid JSON response. Option A trivially satisfies this.
- SQLite can handle ~10M rows with indexed queries in <100ms — sufficient for the challenge test set.
- The problem statement says "Real-time — not cached from yesterday." Option A is strictly compliant; Option B requires careful cache invalidation logic.
- The `data_confidence` flag in the response already signals low-data situations (<20 sessions) — this is a simpler form of the "query reliability" signal that pre-aggregation tries to provide.

**When I would change this:** At 40 live stores with 1000+ events/minute each, Option A would degrade. The fix is to add a TimescaleDB/ClickHouse aggregation layer and keep Option A as a fallback for low-traffic stores. I noted this in DESIGN.md under "known scale limitations."

---

## Decision 4: VLM Usage — Staff Detection and Zone Classification

### The Problem

The HSV colour heuristic for staff detection (dark torso = staff) was unreliable from the entry camera angle (top-down view), and missed staff in non-uniform colours. Zone classification by polygon hit-test works only if the camera is calibrated exactly — but real CCTV placement drifts.

### Options Considered

**Option A — HSV heuristic only (colour-based):** Fast, no API cost, but unreliable from top-down angles. Misclassified ~30% of staff from CAM 3.

**Option B — Fine-tuned classifier:** Train a binary staff/customer classifier on store footage. Requires labelled data we don't have.

**Option C — VLM (Google Gemini) with HSV fallback:** Call `gemini-2.5-flash` on a cropped bounding box. Cache results per track_id for 150 frames (~5s) to limit API calls. Fall back to HSV if no API key.

### The Prompt Used (Staff Detection)

```
You are analyzing a CCTV frame from a retail beauty store (Purplle, Brigade Road, Bangalore).

Look at the person in this image. Determine if they are a STAFF MEMBER or a CUSTOMER.

Staff members typically:
- Wear a uniform (often black or dark-colored clothing with a consistent style)
- May have a store badge or lanyard visible
- Are positioned behind counters, organizing shelves, or assisting customers

Customers typically:
- Wear casual, varied everyday clothing
- Are browsing shelves, holding products, or looking at displays
- May carry personal bags or purses

Respond with EXACTLY one word: STAFF or CUSTOMER.
Do not explain. Just output one word.
```

### What I Chose and Why

**Option C** — Gemini VLM with HSV fallback.

**Why Gemini:** `gemini-2.5-flash` has strong vision capabilities, is fast enough for batch processing, and Google AI Studio provides a free tier suitable for processing a few video clips. It reads clothing *semantics* — not just colour, but whether someone is wearing a consistent uniform, holding stock, or positioned behind a counter. On our test of 20 random person crops from CAM 2 (the floor camera with the most activity), the VLM got 19/20 correct vs HSV getting 14/20.

**The caching design is critical:** Without caching, we'd call the API ~30 times/second per track. With 150-frame caching, we call once per track per 5 seconds — roughly 1–3 API calls per second across all cameras during active periods.

**Where I disagreed with the VLM for zone classification:** I also tested Gemini to identify which product zone a frame shows by reading brand labels visible in the background. It struggled — it confused Faces Canada with NY Bae (adjacent zones, similar product sizes), and misread Lakme for HUL brands from certain angles. The polygon hit-test from `store_layout.json` is more reliable and free. I kept VLM only for staff/customer classification where it clearly outperforms heuristics. This is documented explicitly because it represents a case where I evaluated the AI output and chose *not* to use it.

**Graceful degradation:** If `GEMINI_API_KEY` is not set, the pipeline falls back silently to the HSV heuristic. Everything works end-to-end without any API key.
