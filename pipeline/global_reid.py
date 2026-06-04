"""
Global Re-ID Store — persists visual signatures across all camera runs.

Solves the cross-camera double-counting problem:
  - CAM_ENTRY_01 processes and saves signatures → reid_store.pkl
  - CAM_FLOOR_01 loads those signatures → matches same person → reuses visitor_id
  - CAM_FLOOR_02 does the same → no double counting across cameras

Usage in detect.py:
  store = GlobalReIDStore("../data/reid_store.pkl")
  store.load()
  tracker = VisitorTracker(..., global_reid=store)
  # after processing:
  store.save()
"""

import pickle
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("global-reid")

CROSS_CAM_DISTANCE_THRESHOLD = 0.40   # slightly looser than within-cam (0.35)
MAX_AGE_SECONDS = 3600.0               # forget signatures older than 1 hour


@dataclass
class ReIDRecord:
    visitor_id: str
    visual_sig: np.ndarray
    camera_id: str          # which camera last saw this person
    wall_clock_ts: float    # time.time() when saved
    exit_frame: int


class GlobalReIDStore:
    """Thread-safe (single-process) cross-camera Re-ID registry."""

    def __init__(self, store_path: str):
        self.store_path = Path(store_path)
        self._records: list[ReIDRecord] = []

    # ------------------------------------------------------------------
    def load(self) -> int:
        """Load existing signatures from disk. Returns number of records loaded."""
        if not self.store_path.exists():
            logger.info("No existing Reid store at %s — starting fresh.", self.store_path)
            return 0
        try:
            with open(self.store_path, "rb") as f:
                data = pickle.load(f)
            self._records = data.get("records", [])
            self._prune()
            logger.info("Loaded %d Re-ID records from %s", len(self._records), self.store_path)
            return len(self._records)
        except Exception as e:
            logger.warning("Could not load Reid store: %s — starting fresh.", e)
            self._records = []
            return 0

    def save(self) -> None:
        """Persist current signatures to disk."""
        self._prune()
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.store_path, "wb") as f:
            pickle.dump({"records": self._records}, f)
        logger.info("Saved %d Re-ID records to %s", len(self._records), self.store_path)

    # ------------------------------------------------------------------
    def match(
        self,
        vsig: np.ndarray,
        current_camera_id: str,
        current_wall_ts: float,
    ) -> Optional[str]:
        """
        Try to match vsig against known signatures from OTHER cameras.
        Returns visitor_id if matched, else None.
        """
        best_dist = float("inf")
        best_vid: Optional[str] = None

        for rec in self._records:
            # Skip same-camera matches (handled by per-camera tracker)
            if rec.camera_id == current_camera_id:
                continue
            age_s = current_wall_ts - rec.wall_clock_ts
            if age_s > MAX_AGE_SECONDS:
                continue
            d = float(np.linalg.norm(vsig - rec.visual_sig))
            if d < best_dist:
                best_dist = d
                best_vid = rec.visitor_id

        if best_dist < CROSS_CAM_DISTANCE_THRESHOLD and best_vid is not None:
            logger.debug(
                "Cross-cam Re-ID match: visitor=%s dist=%.3f", best_vid, best_dist
            )
            return best_vid
        return None

    def register(
        self,
        visitor_id: str,
        visual_sig: np.ndarray,
        camera_id: str,
        wall_clock_ts: float,
        exit_frame: int,
    ) -> None:
        """Register or update a visitor's signature (called on track exit)."""
        # Update existing record for this visitor if present
        for rec in self._records:
            if rec.visitor_id == visitor_id:
                rec.visual_sig = visual_sig
                rec.camera_id = camera_id
                rec.wall_clock_ts = wall_clock_ts
                rec.exit_frame = exit_frame
                return
        # New record
        self._records.append(ReIDRecord(
            visitor_id=visitor_id,
            visual_sig=visual_sig,
            camera_id=camera_id,
            wall_clock_ts=wall_clock_ts,
            exit_frame=exit_frame,
        ))

    def visitor_ids(self) -> set[str]:
        """Return all known visitor IDs (for unique visitor counting)."""
        return {r.visitor_id for r in self._records}

    # ------------------------------------------------------------------
    def _prune(self) -> None:
        """Remove records older than MAX_AGE_SECONDS."""
        import time
        now = time.time()
        before = len(self._records)
        self._records = [
            r for r in self._records
            if (now - r.wall_clock_ts) <= MAX_AGE_SECONDS
        ]
        pruned = before - len(self._records)
        if pruned:
            logger.debug("Pruned %d stale Re-ID records.", pruned)
