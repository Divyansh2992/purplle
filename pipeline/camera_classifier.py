"""
Automatic camera position classifier using Gemini Vision.

Given:
  - A store map image (floor plan)
  - Video recordings (no labels)

Gemini Vision:
  1. Reads the store map to understand the layout
  2. Looks at frames from each video
  3. Identifies WHERE in the store each camera is positioned
  4. Assigns: entry | floor | billing | backroom
  5. Identifies visible product zones

No manual configuration needed. Works with any new dataset.

Usage:
    from camera_classifier import classify_all_cameras
    cameras = classify_all_cameras(
        video_dir="../videos",
        store_map_path="../data/store_layout.png",
        api_key="your_gemini_key"
    )
    # cameras = [
    #   {"file": "CAM 1.mp4", "camera_id": "CAM_FLOOR_01", "type": "floor",
    #    "is_backroom": False, "zones": ["FACES_CANADA", "SWISS_BEAUTY"]},
    #   ...
    # ]
"""

import base64
import json
import os
import tempfile
import re
from pathlib import Path

import cv2
import numpy as np


GEMINI_MODEL = "gemini-2.5-flash"

# ── Prompts ────────────────────────────────────────────────────────────────────

STORE_MAP_ANALYSIS_PROMPT = """You are analyzing a retail store floor plan / layout map.

Look at this store map carefully and identify:
1. Where is the main ENTRY / EXIT door?
2. Where is the CASH COUNTER / BILLING area?
3. What product zones / brand areas are visible? (list them)
4. Is there a back room / stock room / storage area?

Respond in JSON format:
{
  "entry_location": "brief description of where entry is (e.g. left side, front center)",
  "billing_location": "brief description of where billing/cash counter is",
  "product_zones": ["zone1", "zone2", ...],
  "has_backroom": true or false,
  "backroom_location": "description or null"
}"""


CAMERA_CLASSIFIER_PROMPT = """You are identifying where a CCTV camera is positioned inside a retail beauty store.

I will show you:
1. The store floor plan / map
2. Several frames from the camera recording

Your task: determine WHERE this camera is and WHAT it covers.

Camera position options:
- ENTRY: Camera looks at the entrance/exit door — you see the door, entrance mat, glass panels, or people entering/leaving
- FLOOR: Camera covers product shelves and browsing areas — you see product displays, brand shelves, customers browsing
- BILLING: Camera covers the cash counter / checkout area — you see a POS terminal, computer, billing desk, or staff processing payments
- BACKROOM: Camera is in a storage/staff area — you see boxes, stock, storage racks, no customers

Also identify any brand names or product zones visible (e.g. "Faces Canada", "Swiss Beauty", "Maybelline", "Lakme").

Respond ONLY in this exact JSON format:
{
  "camera_type": "ENTRY" or "FLOOR" or "BILLING" or "BACKROOM",
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence explaining what you see",
  "visible_zones": ["zone1", "zone2"],
  "suggested_camera_id": "e.g. CAM_ENTRY_01 or CAM_FLOOR_01 or CAM_BILLING_01"
}"""


# ── Image helpers ──────────────────────────────────────────────────────────────

def _img_to_bytes(img: np.ndarray, max_dim: int = 1024) -> bytes:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def _file_to_bytes(path: str) -> bytes:
    img = cv2.imread(path)
    if img is None:
        with open(path, "rb") as f:
            return f.read()
    return _img_to_bytes(img)


def _extract_frames(video_path: str, n: int = 5) -> list[np.ndarray]:
    """Extract n evenly spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n):
        pos = int(total * (i + 0.5) / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames


def _parse_json_response(text: str) -> dict:
    """Extract JSON from Gemini response even if wrapped in markdown."""
    # Strip markdown code blocks
    text = re.sub(r"```(?:json)?", "", text).strip()
    text = text.strip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


# ── Main classifier ────────────────────────────────────────────────────────────

def analyze_store_map(map_path: str, client) -> dict:
    """Send store map to Gemini and get layout understanding."""
    from google.genai import types

    map_bytes = _file_to_bytes(map_path)

    from google.genai import types
    contents = [
        types.Part.from_bytes(data=map_bytes, mime_type="image/jpeg"),
        STORE_MAP_ANALYSIS_PROMPT,
    ]
    response_text = _call_with_retry(client, GEMINI_MODEL, contents)
    result = _parse_json_response(response_text)
    print(f"  Store map analyzed:")
    print(f"    Entry: {result.get('entry_location', '?')}")
    print(f"    Billing: {result.get('billing_location', '?')}")
    print(f"    Zones: {result.get('product_zones', [])}")
    print(f"    Has backroom: {result.get('has_backroom', False)}")
    return result


def _call_with_retry(client, model, contents, max_retries=2) -> str:
    """Call Gemini. On quota errors, raise immediately (don't retry — use fallback instead)."""
    import re as _re
    import time
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(model=model, contents=contents)
            return response.text
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                # Don't wait — raise immediately so caller can use filename fallback
                raise RuntimeError(f"QUOTA_EXHAUSTED: {err[:120]}")
            elif attempt < max_retries - 1:
                time.sleep(3)
            else:
                raise
    raise RuntimeError("Failed after retries")


def classify_camera(
    video_path: str,
    map_path: str,
    client,
    map_context: dict | None = None,
) -> dict:
    """
    Send store map + video frames to Gemini to identify camera position.
    Returns classification dict.
    """
    from google.genai import types

    frames = _extract_frames(video_path, n=5)
    if not frames:
        return {"camera_type": "FLOOR", "confidence": 0.3,
                "reasoning": "Could not read video", "visible_zones": [],
                "suggested_camera_id": "CAM_UNKNOWN"}

    contents = []

    # Add store map if available
    if map_path and os.path.exists(map_path):
        map_bytes = _file_to_bytes(map_path)
        contents.append(types.Part.from_bytes(data=map_bytes, mime_type="image/jpeg"))
        contents.append("This is the store floor plan.\n\nNow here are frames from the camera recording:\n")
    else:
        contents.append("Here are frames from a retail store CCTV camera recording:\n")
    for i, frame in enumerate(frames):
        fb = _img_to_bytes(frame)
        contents.append(types.Part.from_bytes(data=fb, mime_type="image/jpeg"))

    contents.append(CAMERA_CLASSIFIER_PROMPT)

    response_text = _call_with_retry(client, GEMINI_MODEL, contents)
    result = _parse_json_response(response_text)

    # Normalise camera_type
    cam_type = result.get("camera_type", "FLOOR").upper()
    if cam_type not in ("ENTRY", "FLOOR", "BILLING", "BACKROOM"):
        cam_type = "FLOOR"
    result["camera_type"] = cam_type

    return result


def classify_all_cameras(
    video_dir: str,
    store_map_path: str,
    api_key: str | None = None,
) -> list[dict]:
    """
    Auto-classify all video files in video_dir using Gemini Vision.

    Returns list of camera configs ready for the pipeline:
    [
      {
        "file": "CAM 1.mp4",
        "camera_id": "CAM_FLOOR_01",
        "type": "floor",
        "is_backroom": False,
        "zones": ["FACES_CANADA", "SWISS_BEAUTY"],
        "confidence": 0.95,
        "reasoning": "...",
      },
      ...
    ]
    """
    from google import genai

    # Setup client
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        print("⚠ No GEMINI_API_KEY set — camera positions will be guessed from filename order")
        return _fallback_camera_map(video_dir)

    client = genai.Client(api_key=key)
    print(f"✓ Gemini Vision ready ({GEMINI_MODEL})")

    # Step 1: Understand the store map (optional)
    print("\n[1/2] Analyzing store map...")
    map_context = {}
    gemini_available = True
    if store_map_path and os.path.exists(store_map_path):
        try:
            map_context = analyze_store_map(store_map_path, client)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
                print("  ⚠ Gemini quota exhausted — using filename-based classification")
                gemini_available = False
            else:
                print(f"  ⚠ Map analysis failed: {e}")
    else:
        print("  ℹ No store map — classifying from video content only")

    # Step 2: Classify each camera
    video_files = sorted([
        f for f in os.listdir(video_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ])

    # If Gemini is unavailable, use filename fallback for all cameras immediately
    if not gemini_available:
        print(f"\n[2/2] Using filename-based classification for {len(video_files)} cameras...")
        return _fallback_camera_map(video_dir)

    print(f"\n[2/2] Classifying {len(video_files)} cameras...")

    # Track how many of each type we've seen (for naming)
    type_counts = {"ENTRY": 0, "FLOOR": 0, "BILLING": 0, "BACKROOM": 0}
    cameras = []

    for filename in video_files:
        video_path = os.path.join(video_dir, filename)
        print(f"\n  → {filename}")

        try:
            result = classify_camera(video_path, store_map_path, client, map_context)
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                print(f"    ⚠ Gemini quota exhausted — falling back to filename inference")
                # Use filename-based fallback for this specific file
                fallback = _fallback_camera_map_single(filename)
                result = {
                    "camera_type": fallback["type"].upper(),
                    "confidence": fallback["confidence"],
                    "reasoning": fallback["reasoning"],
                    "visible_zones": [],
                    "suggested_camera_id": fallback["camera_id"],
                }
            else:
                print(f"    ⚠ Classification failed: {e[:80]} — using filename inference")
                fallback = _fallback_camera_map_single(filename)
                result = {
                    "camera_type": fallback["type"].upper(),
                    "confidence": fallback["confidence"],
                    "reasoning": fallback["reasoning"],
                    "visible_zones": [],
                    "suggested_camera_id": fallback["camera_id"],
                }

        cam_type   = result["camera_type"]
        confidence = result.get("confidence", 0.5)
        reasoning  = result.get("reasoning", "")
        zones      = result.get("visible_zones", [])

        type_counts[cam_type] += 1
        n = type_counts[cam_type]

        # Build camera_id
        type_map = {
            "ENTRY":    f"CAM_ENTRY_{n:02d}",
            "FLOOR":    f"CAM_FLOOR_{n:02d}",
            "BILLING":  f"CAM_BILLING_{n:02d}",
            "BACKROOM": f"CAM_BACKROOM_{n:02d}",
        }
        camera_id = result.get("suggested_camera_id") or type_map[cam_type]

        print(f"    Type:       {cam_type}  (confidence: {confidence:.0%})")
        print(f"    Camera ID:  {camera_id}")
        print(f"    Reasoning:  {reasoning}")
        print(f"    Zones seen: {zones}")

        cameras.append({
            "file":       filename,
            "camera_id":  camera_id,
            "type":       cam_type.lower(),
            "is_backroom": cam_type == "BACKROOM",
            "zones":      zones,
            "confidence": confidence,
            "reasoning":  reasoning,
        })

    return cameras


def _fallback_camera_map_single(filename: str) -> dict:
    """Infer camera type from a single filename."""
    stem  = os.path.splitext(filename)[0].lower().replace("-","_").replace(" ","_")
    words = set(stem.split("_"))
    ENTRY_KW   = {"entry","entrance","door","gate"}
    BILLING_KW = {"billing","cash","counter","checkout","pos","payment"}
    BACK_KW    = {"back","backroom","stock","storage"}
    if words & ENTRY_KW:
        cam_type = "ENTRY"
    elif words & BILLING_KW:
        cam_type = "BILLING"
    elif words & BACK_KW:
        cam_type = "BACKROOM"
    else:
        cam_type = "FLOOR"
    return {
        "file": filename, "camera_id": f"CAM_{cam_type}_01",
        "type": cam_type.lower(), "is_backroom": cam_type == "BACKROOM",
        "zones": [], "confidence": 0.7, "reasoning": f"Inferred from filename: '{stem}'",
    }


def _fallback_camera_map(video_dir: str) -> list[dict]:
    """
    Fallback when Gemini is unavailable or quota exhausted.

    Priority 1: Infer type from filename keywords (works for named files like
                'entry_cam.mp4', 'billing_area.mp4', 'zone.mp4').
    Priority 2: For numbered files (CAM 1, CAM 2...) use position heuristics.
    """
    files = sorted([
        f for f in os.listdir(video_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ])

    # Keyword → camera type mapping
    ENTRY_KW   = {"entry", "entrance", "door", "gate", "in", "exit"}
    BILLING_KW = {"billing", "cash", "counter", "checkout", "pos", "payment"}
    BACK_KW    = {"back", "backroom", "stock", "storage", "store_room", "godown"}
    FLOOR_KW   = {"floor", "zone", "shelf", "aisle", "shop", "main", "cam"}

    cameras = []
    type_counts = {"ENTRY": 0, "FLOOR": 0, "BILLING": 0, "BACKROOM": 0}

    for i, filename in enumerate(files):
        stem = os.path.splitext(filename)[0].lower().replace("-", "_").replace(" ", "_")
        words = set(stem.split("_"))

        if words & ENTRY_KW:
            cam_type = "ENTRY"
        elif words & BILLING_KW:
            cam_type = "BILLING"
        elif words & BACK_KW:
            cam_type = "BACKROOM"
        elif words & FLOOR_KW:
            cam_type = "FLOOR"
        else:
            # Numbered files (CAM 1, CAM 2…): use position heuristic
            # Most cameras are floor; 1 entry, 1 billing, 1 backroom typical
            total = len(files)
            if total <= 3:
                cam_type = "FLOOR"
            elif i == 0:
                cam_type = "ENTRY"
            elif i == total - 2:
                cam_type = "BILLING"
            elif i == total - 1:
                cam_type = "BACKROOM"
            else:
                cam_type = "FLOOR"

        type_counts[cam_type] += 1
        n = type_counts[cam_type]
        id_map = {"ENTRY": f"CAM_ENTRY_{n:02d}", "FLOOR": f"CAM_FLOOR_{n:02d}",
                  "BILLING": f"CAM_BILLING_{n:02d}", "BACKROOM": f"CAM_BACKROOM_{n:02d}"}
        camera_id = id_map[cam_type]

        print(f"  {filename:30s} → {camera_id} ({cam_type}, keyword-inferred)")
        cameras.append({
            "file":       filename,
            "camera_id":  camera_id,
            "type":       cam_type.lower(),
            "is_backroom": cam_type == "BACKROOM",
            "zones":      [],
            "confidence": 0.7,
            "reasoning":  f"Inferred from filename keywords: '{stem}'",
        })

    return cameras


def save_camera_map(cameras: list[dict], output_path: str):
    """Save classified camera map to JSON for reuse."""
    with open(output_path, "w") as f:
        json.dump({"cameras": cameras}, f, indent=2)
    print(f"\nCamera map saved: {output_path}")


def load_camera_map(path: str) -> list[dict] | None:
    """Load a previously saved camera map (skip re-classification)."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    cameras = data.get("cameras", [])
    if cameras:
        print(f"Loaded saved camera map ({len(cameras)} cameras): {path}")
    return cameras or None
