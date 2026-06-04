"""
Main detection + tracking script.
Processes CCTV clips and emits structured behavioural events.

Pipeline:
  1. Load video clip
  2. Run YOLOv8 person detection per frame
  3. Track with ByteTrack (via ultralytics built-in)
  4. Classify direction (entry/exit) at the threshold line
  5. Classify staff via colour histogram on torso region
  6. Assign visitor_id tokens, handle re-ID across cameras
  7. Emit events via emit.py
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tracker import VisitorTracker
from emit import EventEmitter
from global_reid import GlobalReIDStore


def load_store_layout(layout_path: str) -> dict:
    with open(layout_path) as f:
        return json.load(f)


def get_zone_for_bbox(bbox, zones: list[dict]) -> str | None:
    """Return the first zone whose polygon contains the bbox centre."""
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    for zone in zones:
        if _point_in_polygon(cx, cy, zone["polygon"]):
            return zone["zone_id"]
    return None


def _point_in_polygon(x: float, y: float, polygon: list) -> bool:
    """Ray-casting algorithm."""
    n = len(polygon)
    inside = False
    px, py = polygon[-1]
    for qx, qy in polygon:
        if ((qy > y) != (py > y)) and (x < (qx - px) * (y - py) / (qy - py + 1e-9) + px):
            inside = not inside
        px, py = qx, qy
    return inside


def is_staff_by_uniform(frame: np.ndarray, bbox) -> bool:
    """
    Heuristic: check dominant colour in torso region.
    Retail staff often wear a distinct uniform colour.
    Falls back to False if confidence is low.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1
    # torso = middle third vertically
    ty1 = y1 + h // 3
    ty2 = y1 + 2 * h // 3
    ty1 = max(0, ty1)
    ty2 = min(frame.shape[0], ty2)
    tx1 = max(0, x1)
    tx2 = min(frame.shape[1], x2)
    if ty2 <= ty1 or tx2 <= tx1:
        return False
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Staff uniform: dark navy/black (low V) or bright single hue
    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_s = float(np.mean(hsv[:, :, 1]))
    # Very dark uniform (V < 60) with low saturation → likely staff
    if mean_v < 60 and mean_s < 50:
        return True
    return False


def process_clip(
    video_path: str,
    store_id: str,
    camera_id: str,
    layout: dict,
    output_path: str,
    clip_start_ts: str = "2026-04-10T14:38:00Z",
    staff_color_threshold: float = 0.6,
    force_staff: bool = False,
    reid_store_path: str = "../data/reid_store.pkl",
):
    """Process a single clip and write events to output_path (JSONL)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics not installed. Run: pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    model = YOLO("yolov8n.pt")  # nano for speed; swap to yolov8m for accuracy

    # Load cross-camera Re-ID store (shared across all camera runs)
    global_reid = GlobalReIDStore(reid_store_path)
    global_reid.load()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Get zones + camera config from layout
    store_zones = []
    entry_threshold_y_frac = 0.62   # default; overridden by layout
    is_backroom = False
    for store in layout.get("stores", [layout]):
        if store.get("store_id") == store_id:
            for cam in store.get("cameras", []):
                if cam.get("camera_id") == camera_id:
                    store_zones = cam.get("zones", [])
                    if "entry_threshold_y_frac" in cam:
                        entry_threshold_y_frac = cam["entry_threshold_y_frac"]
                    is_backroom = cam.get("is_backroom", False)
            break

    is_entry_cam = "ENTRY" in camera_id.upper()

    tracker = VisitorTracker(
        store_id=store_id,
        camera_id=camera_id,
        fps=fps,
        entry_threshold_y_frac=entry_threshold_y_frac,
        force_staff=is_backroom or force_staff,
        global_reid=global_reid,
    )
    emitter = EventEmitter(store_id=store_id, camera_id=camera_id, clip_start_ts=clip_start_ts)

    frame_idx = 0
    out_file = open(output_path, "a")

    print(f"Processing {video_path}: {total_frames} frames @ {fps:.1f}fps")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_h, frame_w = frame.shape[:2]
        timestamp = emitter.frame_to_ts(frame_idx)

        # Run detection (only person class = 0)
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=0.3,
            iou=0.5,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        detections = []
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                track_id = int(boxes.id[i])
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i])
                detections.append({"track_id": track_id, "bbox": bbox, "conf": conf})

        # Update tracker and get events
        events = tracker.update(
            frame=frame,
            detections=detections,
            frame_idx=frame_idx,
            timestamp=timestamp,
            zones=store_zones,
            is_entry_cam=is_entry_cam,
            frame_h=frame_h,
        )

        for ev in events:
            out_file.write(json.dumps(ev) + "\n")

        frame_idx += 1
        if frame_idx % (int(fps) * 60) == 0:
            mins = frame_idx / fps / 60
            print(f"  {mins:.1f} min processed...")

    # Flush any open sessions
    final_events = tracker.flush(emitter.frame_to_ts(frame_idx))
    for ev in final_events:
        out_file.write(json.dumps(ev) + "\n")

    out_file.close()
    cap.release()

    # Save updated Re-ID signatures so the next camera can use them
    global_reid.save()
    print(f"Done. Events written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Process CCTV clip and emit events")
    parser.add_argument("video", help="Path to video clip")
    parser.add_argument("--store-id", required=True)
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--layout", default="../data/store_layout.json")
    parser.add_argument("--output", default="../data/events.jsonl")
    parser.add_argument("--clip-start-ts", default="2026-03-03T10:00:00Z")
    parser.add_argument("--force-staff", action="store_true",
                        help="Mark all detections as is_staff=True (use for back room cameras)")
    parser.add_argument("--reid-store", default="../data/reid_store.pkl",
                        help="Path to shared cross-camera Re-ID store (pickle file)")
    args = parser.parse_args()

    layout = load_store_layout(args.layout)
    process_clip(
        video_path=args.video,
        store_id=args.store_id,
        camera_id=args.camera_id,
        layout=layout,
        output_path=args.output,
        force_staff=args.force_staff,
        clip_start_ts=args.clip_start_ts,
        reid_store_path=args.reid_store,
    )


if __name__ == "__main__":
    main()
