"""
Cross-camera Re-ID.

Problem: Each camera runs ByteTrack independently, so:
  - Entry cam:   person = ID_60001 (id_token)
  - Floor cam:   same person = track_id 32 (integer)
  - No link between them → zone events get wrong IDs

Solution:
  1. Entry camera builds a signature store: {id_token → [vsig, ...]}
  2. Floor cameras match each new track against the store
  3. If match found → assign the matched id_token to the floor track
  4. All events (entry + zone) now share the same id_token for the same person

Result: zone counts = real unique visitors, not raw ByteTrack IDs.
"""

import json
import os
import pickle
from pathlib import Path

import cv2
import numpy as np


MATCH_THRESHOLD = 0.55   # histogram distance — lower = stricter
MAX_SIGS_PER_PERSON = 10  # keep last N signatures per person


class CrossCameraReID:
    """
    Shared re-ID store used across all cameras in a single pipeline run.
    Thread-safe for sequential (non-parallel) camera processing.
    """

    def __init__(self, store_path: str | None = None):
        self.store_path = store_path
        # id_token → list of visual signatures (48-dim HSV histogram)
        self._sigs: dict[str, list[np.ndarray]] = {}
        # reverse lookup: (camera_id, track_id) → id_token
        self._track_map: dict[tuple, str] = {}

    # ── Registration (entry camera) ────────────────────────────────────
    def register_entry(self, id_token: str, vsig: np.ndarray):
        """Register a confirmed entry with their visual signature."""
        if vsig is None:
            return
        sigs = self._sigs.setdefault(id_token, [])
        sigs.append(vsig)
        if len(sigs) > MAX_SIGS_PER_PERSON:
            sigs.pop(0)

    def update_signature(self, id_token: str, vsig: np.ndarray):
        """Update an existing person's signature with a newer frame."""
        if vsig is None or id_token not in self._sigs:
            return
        self._sigs[id_token].append(vsig)
        if len(self._sigs[id_token]) > MAX_SIGS_PER_PERSON:
            self._sigs[id_token].pop(0)

    # ── Matching (floor/billing cameras) ───────────────────────────────
    def match_track(
        self,
        camera_id: str,
        track_id: int,
        vsig: np.ndarray,
    ) -> str | None:
        """
        Match a new floor/billing track against known entry signatures.
        Returns matched id_token or None if no match above threshold.
        Caches the result so repeated calls for same (camera_id, track_id) are fast.
        """
        cache_key = (camera_id, track_id)

        # Return cached match
        if cache_key in self._track_map:
            return self._track_map[cache_key]

        if vsig is None or not self._sigs:
            return None

        best_dist = float("inf")
        best_token = None

        for id_token, sigs in self._sigs.items():
            for s in sigs:
                d = float(np.linalg.norm(vsig - s))
                if d < best_dist:
                    best_dist = d
                    best_token = id_token

        if best_dist <= MATCH_THRESHOLD:
            self._track_map[cache_key] = best_token
            return best_token

        return None

    def get_or_create(
        self,
        camera_id: str,
        track_id: int,
        vsig: np.ndarray,
        fallback_id: str,
    ) -> tuple[str, bool]:
        """
        Return (id_token, was_matched).
        If a match is found against entry sigs → return matched id_token.
        Otherwise → return fallback_id and register it as a new person.
        """
        matched = self.match_track(camera_id, track_id, vsig)
        if matched:
            # Update their signature with this new view
            self.update_signature(matched, vsig)
            return matched, True
        else:
            # New person not seen at entry (entered before clip, or entry cam missed them)
            self._track_map[(camera_id, track_id)] = fallback_id
            if vsig is not None:
                self._sigs.setdefault(fallback_id, []).append(vsig)
            return fallback_id, False

    # ── Persistence ────────────────────────────────────────────────────
    def save(self):
        if self.store_path:
            Path(self.store_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.store_path, "wb") as f:
                pickle.dump({"sigs": self._sigs, "track_map": self._track_map}, f)

    def load(self):
        if self.store_path and os.path.exists(self.store_path):
            with open(self.store_path, "rb") as f:
                data = pickle.load(f)
                self._sigs      = data.get("sigs", {})
                self._track_map = data.get("track_map", {})

    # ── Post-process events ────────────────────────────────────────────
    def rewrite_events(self, events_path: str) -> int:
        """
        After all cameras are processed, rewrite events.jsonl:
        - Zone events that were matched via cross-camera Re-ID get their
          visitor_id updated to the correct id_token.

        Returns number of events updated.
        """
        updated = 0
        new_lines = []

        with open(events_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    new_lines.append(line)
                    continue

                # Only update zone events (not entry/exit which already have correct id_token)
                ev_type = ev.get("event_type", "")
                if ev_type in ("zone_entered", "zone_exited", "queue_completed", "queue_abandoned"):
                    camera_id = ev.get("camera_id", "")
                    track_id  = ev.get("track_id")
                    if track_id is not None:
                        mapped = self._track_map.get((camera_id, int(track_id)))
                        if mapped and mapped != ev.get("visitor_id"):
                            ev["visitor_id"] = mapped
                            updated += 1

                new_lines.append(json.dumps(ev))

        with open(events_path, "w") as f:
            f.write("\n".join(new_lines) + "\n")

        return updated


# ── Visual signature helper ────────────────────────────────────────────

def compute_vsig(frame: np.ndarray, bbox) -> np.ndarray | None:
    """48-bin HSV histogram from person crop."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = []
    for ch, bins in zip([0, 1, 2], [16, 16, 16]):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, 256])
        cv2.normalize(h, h)
        hist.append(h.flatten())
    return np.concatenate(hist)
