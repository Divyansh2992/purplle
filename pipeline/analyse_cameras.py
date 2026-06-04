"""
Accurate camera analysis — counts what is actually measurable.

For each camera:
  - Count unique person tracks (via ByteTrack track IDs)
  - Classify each track: staff (dark uniform) vs customer
  - Calculate zone occupancy and dwell times
  - Report peak occupancy and average people per minute

Does NOT attempt entry/exit threshold detection (too noisy for this footage angle).
Entry count is derived from track count on entry camera only.

Usage:
  python analyse_cameras.py --output ../data/events.jsonl
"""

import argparse
import json
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone, timedelta

# Load .env from project root (two levels up from pipeline/)
try:
    from dotenv import load_dotenv
    _env = os.path.join(os.path.dirname(__file__), '..', '.env')
    load_dotenv(_env, override=False)  # override=False: don't overwrite already-set env vars
except ImportError:
    pass

import cv2
import numpy as np
from ultralytics import YOLO
from vlm_classifier import StaffClassifierCache, identify_zone_vlm
from auto_config import (
    detect_clip_start_ts, get_store_id_from_layout,
    get_camera_map, find_pos_csv, print_detected_config,
)
from camera_classifier import (
    classify_all_cameras, save_camera_map, load_camera_map
)
from age_gender import AgeGenderCache
from emit import (
    build_entry_event, build_zone_event, build_queue_event,
    EventEmitter, age_bucket,
)
from cross_camera_reid import CrossCameraReID, compute_vsig as _compute_vsig_reid

STORE_ID        = ""   # set at runtime from store_layout.json — never hardcoded
CLIP_START_TS   = None
CONF_THRESHOLD  = 0.45   # higher confidence = fewer false detections
STAFF_V_MAX     = 70     # HSV Value threshold for dark uniform
STAFF_S_MAX     = 60     # HSV Saturation threshold for dark uniform
REENTRY_DIST    = 0.6    # histogram distance threshold for re-ID
REENTRY_FRAMES  = 900    # max frames gap to consider a re-entry (~30s at 30fps)

# Entry counting fixes
MIN_ENTRY_FRAMES  = 8    # track must be visible ≥ 8 frames before counting (~0.3s at 25fps)
ENTRY_LINE_FRAC   = 0.62 # y-fraction threshold — person must cross from below to above
CY_HISTORY_LEN    = 12   # frames of centroid history to check direction


def frame_to_ts(frame_idx: int, fps: float, clip_start: str = "2026-04-10T14:38:00Z") -> str:
    base = datetime.fromisoformat(clip_start.replace("Z", "+00:00"))
    dt   = base + timedelta(seconds=frame_idx / fps)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def is_staff_by_hsv(frame: np.ndarray, bbox) -> bool:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1
    # Torso = middle third
    ty1 = max(0, y1 + h // 3)
    ty2 = min(frame.shape[0], y1 + 2 * h // 3)
    tx1 = max(0, x1)
    tx2 = min(frame.shape[1], x2)
    if ty2 <= ty1 or tx2 <= tx1:
        return False
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_s = float(np.mean(hsv[:, :, 1]))
    return mean_v < STAFF_V_MAX and mean_s < STAFF_S_MAX


def _visual_sig(frame: np.ndarray, bbox) -> np.ndarray | None:
    """48-bin HSV histogram for re-ID matching."""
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


def get_zone_for_point(cx: float, cy: float, zones: list) -> str | None:
    for zone in zones:
        poly = zone.get("polygon", [])
        if not poly:
            continue
        n = len(poly)
        inside = False
        px, py = poly[-1]
        for qx, qy in poly:
            if ((qy > cy) != (py > cy)) and (cx < (qx - px) * (cy - py) / (qy - py + 1e-9) + px):
                inside = not inside
            px, py = qx, qy
        if inside:
            return zone["zone_id"]
    return None


def analyse_clip(
    video_path: str,
    camera_id: str,
    camera_type: str,
    is_backroom: bool,
    zones: list,
    model: YOLO,
    clip_start_ts: str = "2026-04-10T14:38:00Z",
    reid_store: "CrossCameraReID | None" = None,
) -> list[dict]:
    """Return list of events from a single clip."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ✗ Cannot open {video_path}")
        return []

    fps         = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    duration_s  = total / fps
    print(f"  {camera_id}: {total} frames @ {fps:.0f}fps = {duration_s:.0f}s")

    events        = []
    tracks        = {}
    exited_sigs: list[tuple[str, int, np.ndarray]] = []
    entered_ids: set[str] = set()   # Fix 1: prevent same visitor_id entering twice
    recent_entries: list[tuple[str, float]] = []  # Fix 4: (id_token, timestamp_s) for group detection
    GROUP_WINDOW_S = 3.0   # people entering within 3s = same group
    group_counter  = 0     # incrementing group number

    # Sample 3 frames (25%, 50%, 75%) for uniform color detection
    sample_frames = []
    for frac in [0.25, 0.5, 0.75]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
        ret_s, frame_s = cap.read()
        if ret_s:
            sample_frames.append(frame_s)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # reset

    vlm_staff  = StaffClassifierCache(sample_frames=sample_frames if sample_frames else None)
    age_gender = AgeGenderCache()
    emitter       = EventEmitter(STORE_ID, camera_id, clip_start_ts, fps)
    billing_queue: list[dict] = []   # active queue members: [{track_id, id_token, join_ts, join_frame, position}]

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process every other frame for speed; still accurate
        if frame_idx % 2 != 0:
            frame_idx += 1
            continue

        ts  = frame_to_ts(frame_idx, fps, clip_start_ts)
        res = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=CONF_THRESHOLD,
            iou=0.5,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        current_ids = set()
        if res[0].boxes is not None and res[0].boxes.id is not None:
            boxes = res[0].boxes
            for i in range(len(boxes)):
                tid   = int(boxes.id[i])
                bbox  = boxes.xyxy[i].cpu().numpy()
                conf  = float(boxes.conf[i])
                cx    = (bbox[0] + bbox[2]) / 2
                cy    = (bbox[1] + bbox[3]) / 2
                current_ids.add(tid)

                # Staff classification — position heuristic + VLM
                hsv_result = is_staff_by_hsv(frame, bbox)

                if is_backroom:
                    staff_flag, _conf = True, 1.0

                elif camera_type == "billing":
                    # Billing camera: staff are BEHIND counter = bottom of frame (high y)
                    # Customers are IN FRONT of counter = upper-middle frame (low y)
                    bbox_centre_y = (bbox[1] + bbox[3]) / 2
                    behind_counter = bbox_centre_y > frame_h * 0.65
                    if behind_counter:
                        staff_flag, _conf = True, 0.88
                    else:
                        # Could be customer at counter — use VLM to confirm
                        staff_flag, _conf = vlm_staff.classify(tid, frame, bbox, frame_idx, hsv_result)

                else:
                    staff_flag, _conf = vlm_staff.classify(tid, frame, bbox, frame_idx, hsv_result)

                if tid not in tracks:
                    vsig = _visual_sig(frame, bbox)

                    # Re-entry check
                    is_reentry, reentry_vid = False, None
                    if camera_type == "entry" and not staff_flag and vsig is not None:
                        best_dist, best_vid = float("inf"), None
                        for (prev_vid, exit_frame, prev_sig) in exited_sigs:
                            if frame_idx - exit_frame > REENTRY_FRAMES:
                                continue
                            d = float(np.linalg.norm(vsig - prev_sig))
                            if d < best_dist:
                                best_dist, best_vid = d, prev_vid
                        if best_dist < REENTRY_DIST and best_vid:
                            is_reentry, reentry_vid = True, best_vid

                    if is_reentry and reentry_vid:
                        id_token = reentry_vid
                    elif camera_type in ("floor", "billing") and reid_store is not None:
                        # Cross-camera Re-ID: match against known entry signatures
                        fallback = f"ID_{60000 + tid}"
                        id_token, was_matched = reid_store.get_or_create(
                            camera_id, tid, vsig, fallback
                        )
                        if was_matched:
                            print(f"    ✓ Re-ID: track {tid} on {camera_id} matched to {id_token}")
                    else:
                        id_token = f"ID_{60000 + tid}"

                    # Age / gender prediction (new track only)
                    gender, age, face_hidden = age_gender.predict(tid, frame, bbox, frame_idx)

                    tracks[tid] = {
                        "id_token":         id_token,
                        "first_frame":      frame_idx,
                        "last_frame":       frame_idx,
                        "is_staff":         staff_flag,
                        "staff_votes":      1 if staff_flag else 0,
                        "total_votes":      1,
                        "current_zone":     None,
                        "zone_enter_frame": None,
                        "zone_enter_ts":    None,
                        "vsig":             vsig,
                        "gender":           gender,
                        "age":              age,
                        "face_hidden":      face_hidden,
                        "cx":               cx,
                        "cy":               cy,
                        "cy_history":       [cy],
                        "entered":          False,
                        "exited":           False,
                        "entry_ts":         None,
                    }
                    # NOTE: ENTRY is NOT emitted here — deferred until
                    # the track crosses the threshold with inward movement
                else:
                    tracks[tid]["last_frame"] = frame_idx
                    tracks[tid]["cx"] = cx
                    tracks[tid]["cy"] = cy
                    tracks[tid]["cy_history"].append(cy)
                    if len(tracks[tid]["cy_history"]) > CY_HISTORY_LEN:
                        tracks[tid]["cy_history"].pop(0)
                    new_sig = _visual_sig(frame, bbox)
                    if new_sig is not None:
                        tracks[tid]["vsig"] = new_sig
                        # Keep entry camera signatures fresh in ReID store
                        if (camera_type == "entry" and reid_store is not None
                                and tracks[tid].get("entered")):
                            reid_store.update_signature(tracks[tid]["id_token"], new_sig)

                    # Fix staff: multi-frame voting — accumulate staff_votes
                    # A track is staff if >50% of its classifications say STAFF
                    tracks[tid]["staff_votes"] = tracks[tid].get("staff_votes", 0) + (1 if staff_flag else 0)
                    tracks[tid]["total_votes"] = tracks[tid].get("total_votes", 0) + 1
                    vote_ratio = tracks[tid]["staff_votes"] / max(1, tracks[tid]["total_votes"])
                    tracks[tid]["is_staff"] = vote_ratio > 0.5

                # ── Deferred ENTRY check (entry cam only) ────────────────
                state = tracks[tid]
                if (camera_type == "entry"
                        and not state["is_staff"]
                        and not state["entered"]):
                    cy_hist     = state["cy_history"]
                    threshold_y = frame_h * ENTRY_LINE_FRAC
                    zone_margin = frame_h * 0.15   # ±15% tolerance zone around threshold

                    if len(cy_hist) >= MIN_ENTRY_FRAMES:
                        start_y = cy_hist[0]
                        end_y   = cy_hist[-1]

                        # Condition 1: Clear threshold crossing (outside → inside)
                        crossed = start_y > threshold_y and end_y < threshold_y

                        # Condition 2: Started in tolerance zone AND moved inward significantly
                        in_zone  = abs(start_y - threshold_y) < zone_margin
                        moved_in = start_y - end_y > (frame_h * 0.08)  # moved at least 8% of height

                        # Condition 3: Started clearly outside but close to threshold
                        near_outside = threshold_y < start_y < threshold_y + zone_margin and end_y < threshold_y

                        if crossed or (in_zone and moved_in) or near_outside:
                            id_tok = state["id_token"]

                            # Fix 1: Skip if this visitor already entered (prevents fragmentation duplicates)
                            if id_tok in entered_ids:
                                continue

                            entered_ids.add(id_tok)
                            state["entered"]  = True
                            state["entry_ts"] = ts
                            # Register in cross-camera ReID store
                            if reid_store is not None and state.get("vsig") is not None:
                                reid_store.register_entry(id_tok, state["vsig"])
                            cur_s = frame_idx / fps

                            # Fix 4: Group detection — who entered within GROUP_WINDOW_S of this person?
                            recent_entries[:] = [(i, t) for i, t in recent_entries if cur_s - t <= GROUP_WINDOW_S]
                            if recent_entries:
                                # This person is part of a group
                                group_counter_val = int(recent_entries[0][1] * 1000)  # stable group id
                                g_id   = f"G_{group_counter_val}"
                                g_size = len(recent_entries) + 1
                            else:
                                g_id, g_size = None, None

                            recent_entries.append((id_tok, cur_s))

                            events.append(build_entry_event(
                                store_code=STORE_ID,
                                camera_id=camera_id,
                                id_token=id_tok,
                                event_timestamp=ts,
                                is_staff=False,
                                gender_pred=state["gender"],
                                age_pred=state["age"],
                                is_face_hidden=state["face_hidden"],
                                group_id=g_id,
                                group_size=g_size,
                                event_type="entry",
                            ))

                # ── EXIT detection (entry cam, person who was inside moves out) ─
                if (camera_type == "entry"
                        and not state["is_staff"]
                        and state["entered"]
                        and state.get("exited") is not True):
                    cy_hist     = state["cy_history"]
                    threshold_y = frame_h * ENTRY_LINE_FRAC
                    if len(cy_hist) >= MIN_ENTRY_FRAMES:
                        start_y = cy_hist[0]
                        end_y   = cy_hist[-1]
                        # Exiting: person was inside (start_y < threshold) and now outside
                        exiting = start_y < threshold_y and end_y > threshold_y + (frame_h * 0.05)
                        if exiting:
                            state["exited"] = True
                            events.append(build_entry_event(
                                store_code=STORE_ID,
                                camera_id=camera_id,
                                id_token=state["id_token"],
                                event_timestamp=ts,
                                is_staff=False,
                                gender_pred=state["gender"],
                                age_pred=state["age"],
                                is_face_hidden=state["face_hidden"],
                                group_id=None,
                                group_size=None,
                                event_type="exit",
                            ))

                # Zone transitions
                state = tracks[tid]
                new_zone = get_zone_for_point(cx, cy, zones) if zones else None
                old_zone = state["current_zone"]

                # Build zone metadata
                zone_meta = {}
                if zones:
                    for z in zones:
                        if z.get("zone_id") == (new_zone or old_zone):
                            zone_meta = z
                            break

                if new_zone != old_zone:
                    # Exit old zone — emit zone_exited with dwell time
                    if old_zone is not None:
                        exit_ts = ts
                        # Compute dwell_seconds from zone enter → now
                        dwell_s = 0
                        if state.get("zone_enter_frame") is not None:
                            dwell_s = int((frame_idx - state["zone_enter_frame"]) / fps)

                        ev = build_zone_event(
                            event_type="zone_exited",
                            track_id=tid,
                            store_id=STORE_ID,
                            camera_id=camera_id,
                            zone_id=old_zone,
                            zone_name=zone_meta.get("label", old_zone),
                            zone_type=zone_meta.get("zone_type", "SHELF"),
                            is_revenue_zone=zone_meta.get("is_revenue_zone", True),
                            event_time=exit_ts,
                            hotspot_x=cx,
                            hotspot_y=cy,
                            gender=state["gender"],
                            age=state["age"],
                        )
                        ev["dwell_seconds"] = dwell_s   # extra field for API to use
                        events.append(ev)

                        # Handle billing queue exit
                        is_billing = any(k in old_zone.upper() for k in ("BILLING","QUEUE","CASH","COUNTER"))
                        if is_billing and not state["is_staff"]:
                            # Find this track in billing_queue
                            qentry = next((q for q in billing_queue if q["track_id"] == tid), None)
                            if qentry:
                                billing_queue.remove(qentry)
                                wait_s = int((frame_idx - qentry["join_frame"]) / fps)
                                # No POS yet → treat as abandoned unless very short wait
                                ev_type = "queue_abandoned"
                                events.append(build_queue_event(
                                    event_type=ev_type,
                                    track_id=tid,
                                    store_id=STORE_ID,
                                    camera_id=camera_id,
                                    zone_id=old_zone,
                                    zone_name=zone_meta.get("label", "Billing Queue"),
                                    queue_join_ts=qentry["join_ts"],
                                    queue_exit_ts=exit_ts,
                                    queue_served_ts=None,
                                    wait_seconds=wait_s,
                                    queue_position_at_join=qentry["position"],
                                    hotspot_x=cx, hotspot_y=cy,
                                    gender=state["gender"], age=state["age"],
                                ))

                    # Enter new zone — emit zone_entered
                    if new_zone is not None:
                        for z in zones:
                            if z.get("zone_id") == new_zone:
                                zone_meta = z
                                break
                        is_billing = any(k in new_zone.upper() for k in ("BILLING","QUEUE","CASH","COUNTER"))
                        events.append(build_zone_event(
                            event_type="zone_entered",
                            track_id=tid,
                            store_id=STORE_ID,
                            camera_id=camera_id,
                            zone_id=new_zone,
                            zone_name=zone_meta.get("label", new_zone),
                            zone_type="BILLING" if is_billing else zone_meta.get("zone_type", "SHELF"),
                            is_revenue_zone=zone_meta.get("is_revenue_zone", True),
                            event_time=ts,
                            hotspot_x=cx, hotspot_y=cy,
                            gender=state["gender"], age=state["age"],
                        ))

                        # Track billing queue joins
                        if is_billing and not state["is_staff"]:
                            billing_queue.append({
                                "track_id":  tid,
                                "id_token":  state["id_token"],
                                "join_ts":   ts,
                                "join_frame": frame_idx,
                                "position":  len(billing_queue) + 1,
                            })

                    state["current_zone"]     = new_zone
                    state["zone_enter_frame"] = frame_idx
                    state["zone_enter_ts"]    = ts

        # ── Handle lost tracks: emit dwell + record for re-ID ────────────────
        GRACE_FRAMES = int(fps * 1.5)   # 1.5s grace before treating as lost
        lost_ids = set(tracks.keys()) - current_ids
        for lost_tid in lost_ids:
            lost_state = tracks[lost_tid]
            frames_since_last = frame_idx - lost_state["last_frame"]
            if frames_since_last < GRACE_FRAMES:
                continue  # still within grace period, don't process yet

            # Fix 3: Emit zone_exited with dwell if track disappears inside a zone
            if (lost_state.get("current_zone") and
                    lost_state.get("zone_enter_frame") is not None and
                    frames_since_last == GRACE_FRAMES):
                old_zone = lost_state["current_zone"]
                dwell_s  = int((lost_state["last_frame"] - lost_state["zone_enter_frame"]) / fps)
                zone_meta_l = {}
                for z in zones:
                    if z.get("zone_id") == old_zone:
                        zone_meta_l = z
                        break
                ev = build_zone_event(
                    event_type="zone_exited",
                    track_id=lost_tid,
                    store_id=STORE_ID,
                    camera_id=camera_id,
                    zone_id=old_zone,
                    zone_name=zone_meta_l.get("label", old_zone),
                    zone_type=zone_meta_l.get("zone_type", "SHELF"),
                    is_revenue_zone=zone_meta_l.get("is_revenue_zone", True),
                    event_time=frame_to_ts(lost_state["last_frame"], fps, clip_start_ts),
                    hotspot_x=lost_state.get("cx", 0),
                    hotspot_y=lost_state.get("cy", 0),
                    gender=lost_state["gender"],
                    age=lost_state["age"],
                )
                ev["dwell_seconds"] = max(1, dwell_s)
                events.append(ev)
                lost_state["current_zone"] = None  # mark as processed

            # Record for Re-ID (entry cam only)
            if (camera_type == "entry" and
                    frames_since_last == GRACE_FRAMES and
                    not lost_state["is_staff"] and
                    lost_state.get("vsig") is not None):
                exited_sigs.append((
                    lost_state["id_token"],
                    frame_idx,
                    lost_state["vsig"],
                ))
                exited_sigs[:] = [
                    (v, f, s) for v, f, s in exited_sigs
                    if frame_idx - f <= REENTRY_FRAMES * 2
                ]

        frame_idx += 1

    cap.release()

    # Summary
    unique_tracks = len(tracks)
    staff_tracks  = sum(1 for t in tracks.values() if t["is_staff"])
    cust_tracks   = unique_tracks - staff_tracks
    entry_count   = sum(1 for e in events if e.get("event_type") == "entry")
    print(f"    Unique tracks: {unique_tracks} ({staff_tracks} staff, {cust_tracks} customers)")
    print(f"    Entry events:  {entry_count}")
    print(f"    Total events:  {len(events)}")

    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos",    default="../videos")
    parser.add_argument("--layout",    default="../data/store_layout.json")
    parser.add_argument("--store-map", default=None,
                        help="Store floor plan image. If provided, Gemini auto-classifies cameras.")
    parser.add_argument("--output",    default="../data/events.jsonl")
    parser.add_argument("--data",      default="../data")
    parser.add_argument("--cam-map",        default="../data/camera_map.json",
                        help="Cache file for camera classification (skip re-running Gemini)")
    parser.add_argument("--clip-start-ts", default="2026-04-10T14:38:00Z",
                        help="ISO-8601 UTC start timestamp for all clips")
    args = parser.parse_args()

    global STORE_ID
    STORE_ID = get_store_id_from_layout(args.layout)

    # ── Discover all actual video files in the videos folder ──────────────
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    actual_videos = sorted([
        f for f in os.listdir(args.videos)
        if os.path.splitext(f)[1].lower() in video_exts
    ])
    print(f"\nVideos found in {args.videos}: {len(actual_videos)}")
    for v in actual_videos:
        print(f"  {v}")

    # ── Load or build camera classification map ───────────────────────────
    # The map is valid only if ALL current video files are in it.
    # If any video is new/renamed → re-classify everything.
    saved = load_camera_map(args.cam_map)
    cached_files = {c["file"] for c in (saved or [])}
    new_files    = set(actual_videos) - cached_files

    if saved and not new_files:
        cameras = saved
        print(f"Camera map up to date ({len(cameras)} cameras cached)")
    else:
        if new_files:
            print(f"\nNew/changed videos detected: {new_files}")
            print("Re-classifying ALL cameras with Gemini Vision...")
        else:
            print("\nNo camera map — classifying cameras with Gemini Vision...")

        # Auto-discover store map image
        import glob as _glob
        store_map = args.store_map
        if not store_map:
            for ext in ["*.png", "*.jpg", "*.jpeg"]:
                found = _glob.glob(os.path.join(args.data, ext))
                if found:
                    store_map = found[0]
                    print(f"Store map: {os.path.basename(store_map)}")
                    break

        if store_map and os.path.exists(store_map):
            cameras = classify_all_cameras(
                video_dir=args.videos,
                store_map_path=store_map,
                api_key=os.getenv("GEMINI_API_KEY"),
            )
            save_camera_map(cameras, args.cam_map)
        else:
            print("⚠ No store map image found in data/ — classifying by content only")
            cameras = classify_all_cameras(
                video_dir=args.videos,
                store_map_path=None,
                api_key=os.getenv("GEMINI_API_KEY"),
            )
            save_camera_map(cameras, args.cam_map)

        if not cameras:
            print("⚠ Camera classification failed — processing all as floor cameras")
            cameras = [
                {"file": f, "camera_id": f"CAM_FLOOR_{i+1:02d}",
                 "type": "floor", "is_backroom": False, "zones": []}
                for i, f in enumerate(actual_videos)
            ]

    print_detected_config(args.videos, args.layout, args.data)

    with open(args.layout) as f:
        layout = json.load(f)

    # Build camera → zones map
    cam_zones = {}
    for store in layout.get("stores", []):
        if store.get("store_id") == STORE_ID:
            for cam in store.get("cameras", []):
                cam_zones[cam["camera_id"]] = cam.get("zones", [])

    model = YOLO("yolov8n.pt")

    # Shared cross-camera Re-ID store — processes entry cam first, then floor/billing
    reid_path = os.path.join(args.data, "reid_store.pkl")
    reid_store = CrossCameraReID(store_path=reid_path)
    # Clear old store so this run starts fresh
    if os.path.exists(reid_path):
        os.remove(reid_path)

    # Sort cameras: entry camera FIRST so its signatures are available for floor cameras
    def cam_order(c):
        t = c.get("type", "floor").lower()
        return {"entry": 0, "floor": 1, "billing": 2, "backroom": 3}.get(t, 1)
    cameras = sorted(cameras, key=cam_order)
    print(f"\nCamera processing order (entry first for Re-ID):")
    for c in cameras:
        print(f"  {c.get('type','?'):10s} ← {c.get('file','?')}")

    # Pre-detect all timestamps from OSD so failures can use session median
    all_video_paths = [
        os.path.join(args.videos, c.get("file",""))
        for c in cameras
        if os.path.exists(os.path.join(args.videos, c.get("file","")))
    ]
    from auto_config import detect_session_timestamps
    print(f"\nDetecting timestamps from video OSD...")
    session_ts = detect_session_timestamps(all_video_paths)
    for p, t in session_ts.items():
        print(f"  {os.path.basename(p)}: {t}")

    all_events = []
    for cam in cameras:
        file_key = cam.get("file") or cam.get("source_file", "")
        cam_id   = cam.get("camera_id") or cam.get("id", "")
        cam_type = cam.get("type", "floor")
        is_back  = cam.get("is_backroom", False)

        video = os.path.join(args.videos, file_key)
        if not os.path.exists(video):
            print(f"\n⚠  Skipping {file_key} — file not found at {video}")
            continue

        # Timestamp from OSD (or session median if OSD unreadable)
        clip_ts = session_ts.get(video) or args.clip_start_ts

        # Zones: prefer camera_map zones (with polygon data), fallback to layout zones
        cam_map_zones = cam.get("zones", [])
        if cam_map_zones and isinstance(cam_map_zones[0], dict):
            zones_to_use = cam_map_zones
        else:
            zones_to_use = cam_zones.get(cam_id, [])

        print(f"\n→ {file_key} [{cam_id}]  start={clip_ts}  zones={len(zones_to_use)}")
        events = analyse_clip(
            video_path=video,
            camera_id=cam_id,
            camera_type=cam_type,
            is_backroom=is_back,
            zones=zones_to_use,
            model=model,
            clip_start_ts=clip_ts,
            reid_store=reid_store,
        )
        all_events.extend(events)

    # Write events
    with open(args.output, "w") as f:
        for ev in all_events:
            f.write(json.dumps(ev) + "\n")

    # Post-process: rewrite zone event visitor_ids using cross-camera Re-ID
    updated = reid_store.rewrite_events(args.output)
    reid_store.save()
    print(f"\n✓ Cross-camera Re-ID: {updated} zone events relinked to entry visitor IDs")
    print(f"  Re-ID store: {len(reid_store._sigs)} known persons, {len(reid_store._track_map)} track mappings")

    # Summary — new schema uses different field names
    from collections import Counter
    types     = Counter(e["event_type"] for e in all_events)
    entries   = [e for e in all_events if e.get("event_type") == "entry"]
    cust_ids  = {e["id_token"] for e in entries if not e.get("is_staff", False)}
    gender_breakdown = Counter(e.get("gender_pred") or e.get("gender") for e in entries)

    print(f"\n{'='*50}")
    print(f"Total events:          {len(all_events)}")
    print(f"Unique customer entries:{len(cust_ids)}")
    print(f"Event types:")
    for t, c in types.most_common():
        print(f"  {t}: {c}")
    print(f"Gender breakdown (entries):")
    for g, c in gender_breakdown.most_common():
        print(f"  {g}: {c}")
    print(f"\nOutput: {args.output}")

    # Run POS import
    pos_csv = find_pos_csv(args.data)
    if pos_csv:
        print(f"\nImporting POS: {pos_csv}")
        import subprocess, sys
        subprocess.run([
            sys.executable, "import_pos.py",
            "--csv", pos_csv,
            "--events", args.output,
            "--output", os.path.join(args.data, "pos_transactions.jsonl"),
        ], cwd=os.path.dirname(os.path.abspath(__file__)))


if __name__ == "__main__":
    main()
