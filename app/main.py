"""
FastAPI entrypoint — Store Intelligence API.

Endpoints:
  POST /events/ingest
  GET  /stores/{store_id}/metrics
  GET  /stores/{store_id}/funnel
  GET  /stores/{store_id}/heatmap
  GET  /stores/{store_id}/anomalies
  GET  /health
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

# Load .env from project root
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'), override=False)
except ImportError:
    pass

from fastapi import FastAPI, Depends, Request, Response, Path
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, distinct
from sqlalchemy.exc import SQLAlchemyError

from database import get_db, init_db
from models import IngestRequest, IngestResponse, StoreMetrics, FunnelResponse, HeatmapResponse, AnomalyResponse, HealthResponse
from ingestion import ingest_events, ingest_raw_events
from metrics import get_store_metrics
from daily_metrics import get_metrics_by_date
from pos_summary import get_pos_summary
from funnel import get_funnel
from heatmap import get_heatmap
from anomalies import get_anomalies
from health import get_health

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
)
logger = logging.getLogger("store-api")


def _detect_store_id() -> str:
    """Read store_id from store_layout.json — the single source of truth."""
    for candidate in [
        os.path.join(os.path.dirname(__file__), '..', 'data', 'store_layout.json'),
        os.path.join(os.path.dirname(__file__), 'data', 'store_layout.json'),
    ]:
        if os.path.exists(candidate):
            try:
                layout = json.load(open(candidate))
                stores = layout.get("stores", [])
                if stores:
                    return stores[0]["store_id"]
            except Exception:
                pass
    return "ST1008"   # absolute last resort


# Detect at module load so Swagger shows the real value immediately
DEFAULT_STORE_ID = _detect_store_id()
STORE_ID_DESC   = f"Store identifier (detected from store_layout.json: **{DEFAULT_STORE_ID}**)"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    logger.info("Database initialised  default_store=%s", DEFAULT_STORE_ID)
    yield


app = FastAPI(
    title="Store Intelligence API",
    description=f"""
Real-time retail analytics from CCTV footage.

## Quick Start

All endpoints are pre-configured with your detected store **`{DEFAULT_STORE_ID}`**.
Just click **Try it out** on any endpoint — the store_id is already filled in.

To use a different store, change the `store_id` parameter in each request.

## Available Store
- **`{DEFAULT_STORE_ID}`** — detected from `data/store_layout.json`
""",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware: structured request logging ────────────────────────────────────

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    trace_id = str(uuid.uuid4())[:8]
    request.state.trace_id = trace_id
    start = time.perf_counter()

    try:
        response: Response = await call_next(request)
    except Exception as exc:
        logger.error(
            '{"trace_id":"%s","endpoint":"%s","error":"%s"}',
            trace_id, request.url.path, str(exc),
        )
        raise

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    store_id = request.path_params.get("store_id", "-")

    logger.info(
        "trace_id=%s store_id=%s endpoint=%s method=%s status=%s latency_ms=%s",
        trace_id, store_id, request.url.path, request.method,
        response.status_code, latency_ms,
    )
    response.headers["X-Trace-Id"] = trace_id
    return response


# ── Global exception handler ─────────────────────────────────────────────────

@app.exception_handler(SQLAlchemyError)
async def db_error_handler(request: Request, exc: SQLAlchemyError):
    logger.error("Database error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"error": "database_unavailable", "detail": "Service temporarily unavailable."},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": "An unexpected error occurred."},
    )


# ── Routes ────────────────────────────────────────────────────────────────────

_EXAMPLE_EVENT = {
    "event_id":   "af3b4ff1-b681-453c-bbfd-b21995a88dd2",
    "store_id":   DEFAULT_STORE_ID,
    "camera_id":  "CAM_ENTRY_01",
    "visitor_id": "ID_60004",
    "event_type": "ENTRY",
    "timestamp":  "2026-04-10T14:40:02Z",
    "zone_id":    None,
    "dwell_ms":   0,
    "is_staff":   False,
    "confidence": 0.92,
    "metadata":   {"queue_depth": None, "sku_zone": None, "session_seq": 1},
}

_INGEST_EXAMPLE = {
    "summary": "Single entry event",
    "description": "A customer walking through the entrance door",
    "value": {"events": [_EXAMPLE_EVENT]},
}


@app.post(
    "/events/ingest",
    response_model=IngestResponse,
    summary="Ingest Events (old schema)",
    tags=["Ingest"],
    openapi_extra={"requestBody": {"content": {"application/json": {"examples": {"entry_event": _INGEST_EXAMPLE}}}}},
)
async def ingest(payload: IngestRequest, db=Depends(get_db)):
    """
    Accepts batches of up to 500 events. Idempotent by event_id.
    Partial success on malformed events — others still ingested.
    """
    return await ingest_events(payload.events, db)


_RAW_EXAMPLE = {
    "summary": "Entry event (new pipeline schema)",
    "description": "Event as emitted by analyse_cameras.py",
    "value": {
        "events": [{
            "event_id":        "af3b4ff1-b681-453c-bbfd-b21995a88dd2",
            "event_type":      "entry",
            "id_token":        "ID_60004",
            "visitor_id":      "ID_60004",
            "store_code":      DEFAULT_STORE_ID,
            "store_id":        DEFAULT_STORE_ID,
            "camera_id":       "CAM_ENTRY_01",
            "event_timestamp": "2026-04-10T14:40:02Z",
            "is_staff":        False,
            "gender_pred":     "F",
            "age_pred":        28,
            "is_face_hidden":  False,
            "group_id":        None,
            "group_size":      None,
        }]
    },
}


@app.post(
    "/events/ingest/raw",
    summary="Ingest Events (pipeline schema)",
    tags=["Ingest"],
    openapi_extra={"requestBody": {"content": {"application/json": {"examples": {"entry_event": _RAW_EXAMPLE}}}}},
)
async def ingest_raw(payload: dict, db=Depends(get_db)):
    """
    Accept new-format events from analyse_cameras.py pipeline.
    Normalises event_type (entry→ENTRY), uses visitor_id from Re-ID.
    Idempotent by deterministic event_id.
    """
    return await ingest_raw_events(payload.get("events", []), db)


def store_path(description: str = ""):
    """Path parameter with auto-detected store_id as example in Swagger."""
    return Path(
        ...,   # required — FastAPI path params cannot have defaults
        examples={
            "detected": {
                "summary": f"Auto-detected from store_layout.json",
                "value": DEFAULT_STORE_ID,
            }
        },
        description=f"{description} — detected value: `{DEFAULT_STORE_ID}`",
    )


@app.get("/stores/{store_id}/metrics", response_model=StoreMetrics,
         summary="Store Metrics", tags=["Analytics"])
async def metrics(
    store_id: str = store_path("Unique store identifier"),
    db=Depends(get_db)
):
    """Unique visitors, conversion rate, dwell times, queue depth, abandonment rate."""
    return await get_store_metrics(store_id, db)


@app.get("/stores/{store_id}/funnel", response_model=FunnelResponse,
         summary="Conversion Funnel", tags=["Analytics"])
async def funnel(
    store_id: str = store_path("Store identifier"),
    db=Depends(get_db)
):
    """Entry → Zone Visit → Billing Queue → Purchase with drop-off % at each stage."""
    return await get_funnel(store_id, db)


@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse,
         summary="Zone Heatmap", tags=["Analytics"])
async def heatmap(
    store_id: str = store_path("Store identifier"),
    db=Depends(get_db)
):
    """Zone visit frequency + avg dwell time, normalised 0–100."""
    return await get_heatmap(store_id, db)


@app.get("/stores/{store_id}/anomalies", response_model=AnomalyResponse,
         summary="Active Anomalies", tags=["Analytics"])
async def anomalies(
    store_id: str = store_path("Store identifier"),
    db=Depends(get_db)
):
    """Detect: BILLING_QUEUE_SPIKE, CONVERSION_DROP, DEAD_ZONE, STALE_FEED."""
    return await get_anomalies(store_id, db)


@app.get("/stores/{store_id}/daily", response_model=None,
         summary="Daily Breakdown", tags=["Analytics"])
async def daily(
    store_id: str = store_path("Store identifier"),
    db=Depends(get_db)
):
    """Per-date breakdown — one metrics object per recording date."""
    return {"store_id": store_id, "dates": await get_metrics_by_date(store_id, db)}


@app.get("/stores/{store_id}/pos", response_model=None,
         summary="POS Summary", tags=["Analytics"])
async def pos(store_id: str = store_path("Store identifier")):
    """Sales data from POS CSV — orders, revenue, top brands, staff performance."""
    return get_pos_summary(store_id)


@app.get("/stores", response_model=None, summary="List Available Stores", tags=["Discovery"])
async def list_stores(db=Depends(get_db)):
    """
    Returns all store IDs that have data in the system.
    Use these IDs in the `store_id` path parameter of other endpoints.
    The default store is automatically detected from store_layout.json.
    """
    from database import EventRecord
    result = await db.execute(select(distinct(EventRecord.store_id)))
    store_ids = sorted([r[0] for r in result.all() if r[0]])

    return {
        "default_store_id": DEFAULT_STORE_ID,
        "detected_from": "data/store_layout.json",
        "stores_with_data": store_ids,
        "note": "Use any store_id from stores_with_data in the Analytics endpoints",
    }


@app.get("/health", response_model=HealthResponse, summary="Health Check", tags=["System"])
async def health(db=Depends(get_db)):
    """Service status + per-store last event timestamp + STALE_FEED warning."""
    return await get_health(db)
