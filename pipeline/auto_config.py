"""
Auto-detect clip configuration from video files.

Reads the OSD (on-screen display) timestamp burned into the top-right of
each CCTV frame using OCR, converts it from IST to UTC, and returns the
correct clip_start_ts automatically.

Also auto-discovers the store_id and CSV file from the data directory.

This makes the pipeline work with any new recording without code changes.
"""

import glob
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np


def _read_osd_timestamp(video_path: str) -> str | None:
    """
    OCR the OSD timestamp from a CCTV frame.

    Strategy:
    1. Crop the top-right region where the timestamp lives.
    2. Try multiple preprocessing pipelines to handle different camera overlays.
    3. Extract a full DD/MM/YYYY HH:MM:SS if possible; fall back to HH:MM:SS only.
    4. If only time found, pair with date from the video file's modification time
       or the fallback date.

    Returns ISO-8601 UTC string or None.
    """
    try:
        import pytesseract
        import tempfile
    except ImportError:
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    best_ts = None
    for frame_idx in range(15):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % 3 != 0:
            continue

        h, w = frame.shape[:2]
        # Crop top-right 50% x top 12% — where OSD timestamp lives
        crop = frame[0:int(h * 0.12), int(w * 0.50):]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        big  = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # Try multiple threshold approaches
        preprocessed = []
        _, t1 = cv2.threshold(big, 200, 255, cv2.THRESH_BINARY_INV)
        preprocessed.append(t1)
        _, t2 = cv2.threshold(big, 180, 255, cv2.THRESH_BINARY)
        preprocessed.append(t2)
        t3 = cv2.adaptiveThreshold(big, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 3)
        preprocessed.append(t3)

        for img in preprocessed:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                cv2.imwrite(tmp.name, img)
                try:
                    text = pytesseract.image_to_string(
                        tmp.name, config="--psm 6 --oem 3"
                    ).strip()
                finally:
                    os.unlink(tmp.name)

            # Try full datetime first: DD/MM/YYYY HH:MM:SS
            full = re.search(
                r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\s+(\d{2}):(\d{2}):(\d{2})", text
            )
            if full:
                dd, mm, yyyy, hh, mi, ss = full.groups()
                best_ts = f"{yyyy}-{int(mm):02d}-{int(dd):02d}T{hh}:{mi}:{ss}"
                break

            # Fallback: time only (HH:MM:SS)
            time_only = re.search(r"(\d{2}):(\d{2}):(\d{2})", text)
            if time_only and best_ts is None:
                hh, mi, ss = time_only.groups()
                best_ts = f"TIME_ONLY:{hh}:{mi}:{ss}"

        if best_ts and not best_ts.startswith("TIME_ONLY"):
            break

    cap.release()

    if not best_ts:
        return None

    # If we only got the time, use file modification date as the date
    if best_ts.startswith("TIME_ONLY:"):
        _, hh, mi, ss = best_ts.split(":")
        mtime = os.path.getmtime(video_path)
        file_dt = datetime.fromtimestamp(mtime)
        best_ts = f"{file_dt.year}-{file_dt.month:02d}-{file_dt.day:02d}T{hh}:{mi}:{ss}"

    # Convert IST → UTC
    try:
        dt_ist = datetime.strptime(best_ts, "%Y-%m-%dT%H:%M:%S")
        dt_utc = dt_ist - timedelta(hours=5, minutes=30)
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def detect_clip_start_ts(video_path: str, fallback: str = "2026-04-10T14:38:00Z") -> str:
    """
    Auto-detect clip start timestamp from OSD.
    Falls back to provided default if OCR fails.
    """
    ts = _read_osd_timestamp(video_path)
    if ts:
        print(f"    Auto-detected timestamp: {ts} (from OSD)")
        return ts
    print(f"    Could not read OSD timestamp — using fallback: {fallback}")
    return fallback


def find_pos_csv(data_dir: str) -> str | None:
    """Find the POS CSV file in the data directory (any filename)."""
    patterns = [
        os.path.join(data_dir, "*.csv"),
        os.path.join(data_dir, "**/*.csv"),
    ]
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        # Exclude store_layout files
        csvs = [f for f in files if "layout" not in f.lower()]
        if csvs:
            # Return the most recently modified one
            return max(csvs, key=os.path.getmtime)
    return None


def get_store_id_from_layout(layout_path: str) -> str:
    """Read store_id from store_layout.json."""
    try:
        with open(layout_path) as f:
            layout = json.load(f)
        stores = layout.get("stores", [])
        if stores:
            return stores[0]["store_id"]
    except Exception:
        pass
    return "ST1008"  # fallback


def get_camera_map(layout_path: str) -> list[dict]:
    """
    Build camera map from store_layout.json.
    Each entry: {file, camera_id, type, is_backroom}
    """
    try:
        with open(layout_path) as f:
            layout = json.load(f)
        cameras = []
        for store in layout.get("stores", []):
            for cam in store.get("cameras", []):
                cameras.append({
                    "file":        cam.get("source_file", ""),
                    "camera_id":   cam["camera_id"],
                    "type":        cam.get("type", "floor"),
                    "is_backroom": cam.get("is_backroom", False),
                })
        return cameras
    except Exception:
        return []


def print_detected_config(videos_dir: str, layout_path: str, data_dir: str):
    """Print what the pipeline auto-detected — useful for debugging new datasets."""
    store_id = get_store_id_from_layout(layout_path)
    cameras  = get_camera_map(layout_path)
    csv_file = find_pos_csv(data_dir)

    print("\n=== Auto-detected configuration ===")
    print(f"Store ID:  {store_id}")
    print(f"POS CSV:   {csv_file or 'NOT FOUND'}")
    print(f"Cameras:   {len(cameras)} configured")
    for cam in cameras:
        vpath = os.path.join(videos_dir, cam["file"])
        exists = "✓" if os.path.exists(vpath) else "✗ MISSING"
        ts = "auto" if os.path.exists(vpath) else "—"
        print(f"  {exists}  {cam['file']:20s} → {cam['camera_id']} ({cam['type']})")
    print("===================================\n")
