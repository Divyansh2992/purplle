"""
Re-ID and tracking logic.

Responsibilities:
- Map YOLOv8/ByteTrack track_ids → stable visitor_id tokens
- Detect entry/exit by crossing the threshold line
- Detect re-entry (same physical person returns)
- Handle zone enter/exit/dwell transitions
- Flag staff by uniform heuristic
- Handle groups (each bounding box → separate ENTRY event)
- Cross-camera Re-ID via GlobalReIDStore
"""

import hashlib
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from emit import EventEmitter, build_event


DWELL_EMIT_INTERVAL_S = 30.0   # emit ZONE_DWELL every 30s of continuous presence
REENTRY_COOLDOWN_S = 60.0      # minimum gap between EXIT and REENTRY for same visual signature
ENTRY_LINE_FRAC = 0.45          # y-fraction for entry threshold on entry cam
BILLING_ZONE_KEYWORDS = ("BILLING", "CHECKOUT", "COUNTER", "CASHIER")


def _make_visitor_id(seed: str) -> str:
    h = hashlib.md5(seed.encode()).hexdigest()[:6]
    return f"VIS_{h}"


def _bbox_centre(bbox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _visual_signature(frame: np.ndarray, bbox) -> np.ndarray:
    """Compact colour histogram of the person crop — used for re-ID matching."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros(48, dtype=np.float32)
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = []
    for ch, bins in zip([0, 1, 2], [16, 16, 16]):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, 256])
        cv2.normalize(h, h)
        hist.append(h.flatten())
    return np.concatenate(hist)


def _sig_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


@dataclass
class TrackState:
    track_id: int
    visitor_id: str
    is_staff: bool
    confidence: float
    current_zone: Optional[str] = None
    zone_enter_ts: Optional[str] = None
    zone_enter_frame: Optional[int] = None
    last_dwell_emit_frame: Optional[int] = None
    session_seq: int = 0
    entered: bool = False          # crossed entry threshold inbound
    exited: bool = False
    last_centre: Optional[tuple] = None
    visual_sig: Optional[np.ndarray] = None
    first_seen_frame: int = 0
    last_seen_frame: int = 0


class VisitorTracker:
    def __init__(
        self,
        store_id: str,
        camera_id: str,
        fps: float,
        entry_threshold_y_frac: float = 0.62,
        force_staff: bool = False,
        global_reid=None,   # optional GlobalReIDStore for cross-camera Re-ID
    ):
        self.store_id = store_id
        self.camera_id = camera_id
        self.fps = fps
        self.entry_threshold_y_frac = entry_threshold_y_frac
        self.force_staff = force_staff
        self.global_reid = global_reid
        self.emitter = EventEmitter(store_id=store_id, camera_id=camera_id)

        # Active tracks: track_id → TrackState
        self._active: dict[int, TrackState] = {}
        # Completed sessions for re-entry detection: list of (visitor_id, exit_frame, visual_sig)
        self._exited: list[tuple[str, int, np.ndarray]] = []
        # Queue depth in billing zone
        self._billing_queue: dict[str, int] = defaultdict(int)  # zone_id → count

    # ------------------------------------------------------------------
    def update(
        self,
        frame: np.ndarray,
        detections: list[dict],
        frame_idx: int,
        timestamp: str,
        zones: list[dict],
        is_entry_cam: bool,
        frame_h: int,
    ) -> list[dict]:
        events = []
        current_track_ids = {d["track_id"] for d in detections}

        for det in detections:
            tid = det["track_id"]
            bbox = det["bbox"]
            conf = det["conf"]
            cx, cy = _bbox_centre(bbox)

            vsig = _visual_signature(frame, bbox)
            is_staff = self.force_staff or self._classify_staff(frame, bbox)

            if tid not in self._active:
                # New track — check if it's a re-entry
                visitor_id, is_reentry = self._resolve_visitor_id(vsig, frame_idx)
                state = TrackState(
                    track_id=tid,
                    visitor_id=visitor_id,
                    is_staff=is_staff,
                    confidence=conf,
                    visual_sig=vsig,
                    first_seen_frame=frame_idx,
                    last_seen_frame=frame_idx,
                )
                self._active[tid] = state

                if is_entry_cam and is_reentry:
                    state.entered = True
                    state.session_seq += 1
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=visitor_id,
                        event_type="REENTRY",
                        timestamp=timestamp,
                        zone_id=None,
                        dwell_ms=0,
                        is_staff=is_staff,
                        confidence=conf,
                        session_seq=state.session_seq,
                    ))
            else:
                state = self._active[tid]
                state.last_seen_frame = frame_idx
                state.confidence = conf
                if vsig is not None:
                    state.visual_sig = vsig

            state = self._active[tid]

            # ── Entry / Exit detection (entry cam only) ──────────────────
            if is_entry_cam:
                entry_line_y = frame_h * self.entry_threshold_y_frac
                prev_cy = state.last_centre[1] if state.last_centre else cy

                if not state.entered and prev_cy > entry_line_y and cy <= entry_line_y:
                    # Moving upward (inbound) across line → ENTRY
                    state.entered = True
                    state.exited = False
                    state.session_seq += 1
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=state.visitor_id,
                        event_type="ENTRY",
                        timestamp=timestamp,
                        zone_id=None,
                        dwell_ms=0,
                        is_staff=state.is_staff,
                        confidence=conf,
                        session_seq=state.session_seq,
                    ))

                elif state.entered and not state.exited and prev_cy <= entry_line_y and cy > entry_line_y:
                    # Moving downward (outbound) → EXIT
                    state.exited = True
                    state.session_seq += 1
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=state.visitor_id,
                        event_type="EXIT",
                        timestamp=timestamp,
                        zone_id=None,
                        dwell_ms=0,
                        is_staff=state.is_staff,
                        confidence=conf,
                        session_seq=state.session_seq,
                    ))
                    self._record_exit(state, frame_idx)

            # ── Zone tracking (floor/billing cams) ───────────────────────
            current_zone = self._zone_for_point(cx, cy, zones)
            prev_zone = state.current_zone

            if current_zone != prev_zone:
                # Zone exit
                if prev_zone is not None:
                    dwell_ms = self._dwell_ms(state.zone_enter_frame, frame_idx)
                    state.session_seq += 1
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=state.visitor_id,
                        event_type="ZONE_EXIT",
                        timestamp=timestamp,
                        zone_id=prev_zone,
                        dwell_ms=dwell_ms,
                        is_staff=state.is_staff,
                        confidence=conf,
                        session_seq=state.session_seq,
                    ))
                    if self._is_billing(prev_zone):
                        self._billing_queue[prev_zone] = max(0, self._billing_queue[prev_zone] - 1)

                # Zone enter
                if current_zone is not None:
                    state.session_seq += 1
                    qd = self._billing_queue.get(current_zone, 0)
                    ev_type = "BILLING_QUEUE_JOIN" if self._is_billing(current_zone) and qd > 0 else "ZONE_ENTER"
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=state.visitor_id,
                        event_type=ev_type,
                        timestamp=timestamp,
                        zone_id=current_zone,
                        dwell_ms=0,
                        is_staff=state.is_staff,
                        confidence=conf,
                        session_seq=state.session_seq,
                        queue_depth=qd if ev_type == "BILLING_QUEUE_JOIN" else None,
                        sku_zone=current_zone,
                    ))
                    if self._is_billing(current_zone):
                        self._billing_queue[current_zone] += 1

                state.current_zone = current_zone
                state.zone_enter_frame = frame_idx
                state.last_dwell_emit_frame = frame_idx

            else:
                # Continuous dwell — emit ZONE_DWELL every 30s
                if current_zone is not None and state.zone_enter_frame is not None:
                    frames_since_last = frame_idx - (state.last_dwell_emit_frame or state.zone_enter_frame)
                    if frames_since_last >= self.fps * DWELL_EMIT_INTERVAL_S:
                        dwell_ms = self._dwell_ms(state.zone_enter_frame, frame_idx)
                        state.session_seq += 1
                        events.append(build_event(
                            store_id=self.store_id,
                            camera_id=self.camera_id,
                            visitor_id=state.visitor_id,
                            event_type="ZONE_DWELL",
                            timestamp=timestamp,
                            zone_id=current_zone,
                            dwell_ms=dwell_ms,
                            is_staff=state.is_staff,
                            confidence=conf,
                            session_seq=state.session_seq,
                            sku_zone=current_zone,
                        ))
                        state.last_dwell_emit_frame = frame_idx

            state.last_centre = (cx, cy)

        # ── Handle lost tracks ──────────────────────────────────────────
        lost_ids = set(self._active.keys()) - current_track_ids
        # Allow a few frames of missing before declaring lost (grace period)
        grace_frames = int(self.fps * 2)
        for tid in list(lost_ids):
            state = self._active[tid]
            if frame_idx - state.last_seen_frame > grace_frames:
                # Emit BILLING_QUEUE_ABANDON if left billing without purchase signal
                if state.current_zone and self._is_billing(state.current_zone):
                    state.session_seq += 1
                    events.append(build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=state.visitor_id,
                        event_type="BILLING_QUEUE_ABANDON",
                        timestamp=timestamp,
                        zone_id=state.current_zone,
                        dwell_ms=self._dwell_ms(state.zone_enter_frame, state.last_seen_frame),
                        is_staff=state.is_staff,
                        confidence=state.confidence,
                        session_seq=state.session_seq,
                    ))
                    self._billing_queue[state.current_zone] = max(0, self._billing_queue[state.current_zone] - 1)

                self._record_exit(state, state.last_seen_frame)
                del self._active[tid]

        return events

    def flush(self, timestamp: str) -> list[dict]:
        """Emit EXIT events for any still-active tracks at end of clip."""
        events = []
        for tid, state in self._active.items():
            if state.entered and not state.exited:
                state.session_seq += 1
                events.append(build_event(
                    store_id=self.store_id,
                    camera_id=self.camera_id,
                    visitor_id=state.visitor_id,
                    event_type="EXIT",
                    timestamp=timestamp,
                    zone_id=None,
                    dwell_ms=0,
                    is_staff=state.is_staff,
                    confidence=state.confidence,
                    session_seq=state.session_seq,
                ))
        self._active.clear()
        return events

    # ------------------------------------------------------------------
    def _resolve_visitor_id(self, vsig: np.ndarray, frame_idx: int) -> tuple[str, bool]:
        """
        Match vsig against:
        1. Per-camera exited tracks (same-camera re-entry)
        2. GlobalReIDStore (cross-camera — person moved from another camera)
        """
        best_dist = float("inf")
        best_vid = None

        # Layer 1: same-camera re-entry
        for vid, exit_frame, esig in self._exited:
            frames_since_exit = frame_idx - exit_frame
            if frames_since_exit > self.fps * REENTRY_COOLDOWN_S * 5:
                continue  # too old to match
            d = _sig_distance(vsig, esig)
            if d < best_dist:
                best_dist = d
                best_vid = vid

        is_reentry = best_dist < 0.35 and best_vid is not None
        if is_reentry:
            return best_vid, True

        # Layer 2: cross-camera Re-ID
        if self.global_reid is not None:
            cross_cam_vid = self.global_reid.match(
                vsig=vsig,
                current_camera_id=self.camera_id,
                current_wall_ts=time.time(),
            )
            if cross_cam_vid is not None:
                return cross_cam_vid, True  # same person, different camera

        return _make_visitor_id(str(uuid.uuid4())), False

    def _record_exit(self, state: TrackState, frame_idx: int):
        if state.visual_sig is not None:
            self._exited.append((state.visitor_id, frame_idx, state.visual_sig))
            # Also register in the global store so other cameras can match
            if self.global_reid is not None:
                self.global_reid.register(
                    visitor_id=state.visitor_id,
                    visual_sig=state.visual_sig,
                    camera_id=self.camera_id,
                    wall_clock_ts=time.time(),
                    exit_frame=frame_idx,
                )
        # Prune old per-camera records
        cutoff = frame_idx - int(self.fps * REENTRY_COOLDOWN_S * 6)
        self._exited = [(v, f, s) for v, f, s in self._exited if f > cutoff]

    def _zone_for_point(self, cx: float, cy: float, zones: list[dict]) -> Optional[str]:
        for zone in zones:
            poly = zone.get("polygon", [])
            if poly and self._in_poly(cx, cy, poly):
                return zone["zone_id"]
        return None

    @staticmethod
    def _in_poly(x, y, poly) -> bool:
        n = len(poly)
        inside = False
        px, py = poly[-1]
        for qx, qy in poly:
            if ((qy > y) != (py > y)) and (x < (qx - px) * (y - py) / (qy - py + 1e-9) + px):
                inside = not inside
            px, py = qx, qy
        return inside

    @staticmethod
    def _is_billing(zone_id: str) -> bool:
        return any(k in zone_id.upper() for k in BILLING_ZONE_KEYWORDS)

    def _dwell_ms(self, enter_frame: Optional[int], current_frame: int) -> int:
        if enter_frame is None:
            return 0
        return int((current_frame - enter_frame) / self.fps * 1000)

    @staticmethod
    def _classify_staff(frame: np.ndarray, bbox) -> bool:
        """Colour-histogram heuristic for staff uniform detection."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h = y2 - y1
        ty1, ty2 = y1 + h // 3, y1 + 2 * h // 3
        ty1, ty2 = max(0, ty1), min(frame.shape[0], ty2)
        tx1, tx2 = max(0, x1), min(frame.shape[1], x2)
        if ty2 <= ty1 or tx2 <= tx1:
            return False
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_v = float(np.mean(hsv[:, :, 2]))
        mean_s = float(np.mean(hsv[:, :, 1]))
        return mean_v < 60 and mean_s < 50
