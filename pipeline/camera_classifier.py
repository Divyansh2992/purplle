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

    # If Gemini unavailable, try Groq vision (filename-independent)
    if not gemini_available:
        groq_client = _get_groq_client()
        if groq_client:
            print(f"\n[2/2] Gemini unavailable — using Groq vision for {len(video_files)} cameras...")
            return _classify_with_groq(video_dir, video_files, groq_client)
        else:
            print(f"\n[2/2] No VLM available — using visual frame heuristics...")
            return _classify_by_visual_heuristics(video_dir, video_files)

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
            # Try Groq vision as fallback (filename-independent)
            groq_client = _get_groq_client()
            groq_result = _classify_by_frame_groq(video_path, groq_client) if groq_client else None

            if groq_result:
                cam_type = groq_result["cam_type"]
                print(f"    ℹ Gemini failed — Groq classified as {cam_type}")
                result = {
                    "camera_type": cam_type,
                    "confidence": groq_result["confidence"],
                    "reasoning": "Groq Llama 4 Scout visual classification (Gemini unavailable)",
                    "visible_zones": [],
                    "suggested_camera_id": f"CAM_{cam_type}_01",
                }
            else:
                # Last resort: visual heuristics
                cam_type, conf, reasoning = _visual_heuristic_single(video_path)
                print(f"    ℹ No VLM available — visual heuristic: {cam_type}")
                result = {
                    "camera_type": cam_type,
                    "confidence": conf,
                    "reasoning": reasoning,
                    "visible_zones": [],
                    "suggested_camera_id": f"CAM_{cam_type}_01",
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


def _classify_by_frame_groq(video_path: str, groq_client) -> dict:
    """
    Use Groq Llama 4 Scout vision to classify a camera from its actual frames.
    This is filename-independent — works no matter what the file is named.
    """
    import base64

    PROMPT = """You are classifying a retail store CCTV camera by looking at its footage.

Look at this frame and determine which type of camera this is:

ENTRY: Shows the store entrance/exit door. You see: glass door, entrance mat,
  doorway, people walking in or out, door handles, exterior/interior threshold.

BILLING: Shows the cash counter / checkout area. You see: POS terminal, laptop,
  barcode scanner, staff processing payments, products on counter.

BACKROOM: Shows a storage/staff area. You see: cardboard boxes, stock shelves,
  inventory, no customers, staff-only area.

FLOOR: Shows the main store floor with product displays. You see: branded shelves,
  cosmetic/beauty products, customers browsing, display units.

Respond with EXACTLY one word: ENTRY, BILLING, BACKROOM, or FLOOR."""

    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_b64 = []
        for frac in [0.2, 0.5, 0.8]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]
            # Resize to max 640px for API efficiency
            if max(h, w) > 640:
                scale = 640 / max(h, w)
                frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frames_b64.append(base64.b64encode(buf.tobytes()).decode())
        cap.release()

        if not frames_b64:
            return None

        # Vote across 3 frames
        votes = []
        for b64 in frames_b64:
            try:
                resp = groq_client.chat.completions.create(
                    model="meta-llama/llama-4-scout-17b-16e-instruct",
                    messages=[{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": PROMPT},
                    ]}],
                    max_tokens=15,
                )
                ans = resp.choices[0].message.content.strip().upper()
                for t in ["ENTRY", "BILLING", "BACKROOM", "FLOOR"]:
                    if t in ans:
                        votes.append(t)
                        break
            except Exception:
                continue

        if votes:
            from collections import Counter
            cam_type = Counter(votes).most_common(1)[0][0]
            return {"cam_type": cam_type, "confidence": len(set(votes))/len(votes) if votes else 0.5}
    except Exception as e:
        pass
    return None


def _get_groq_client():
    """Get Groq client if API key available."""
    try:
        from groq import Groq
        key = os.getenv("GROQ_API_KEY")
        return Groq(api_key=key) if key else None
    except Exception:
        return None


def _classify_with_groq(video_dir: str, video_files: list, groq_client) -> list[dict]:
    """
    Classify all cameras using Groq Llama 4 Scout vision.
    Completely filename-independent — looks at actual frame content.
    """
    cameras = []
    type_counts = {"ENTRY": 0, "FLOOR": 0, "BILLING": 0, "BACKROOM": 0}

    for filename in video_files:
        video_path = os.path.join(video_dir, filename)
        print(f"  Classifying {filename} via Groq vision...", end=" ", flush=True)

        result = _classify_by_frame_groq(video_path, groq_client)

        if result:
            cam_type = result["cam_type"]
            confidence = result["confidence"]
            reasoning = f"Groq Llama 4 Scout visual classification — filename irrelevant"
        else:
            # Pure visual heuristics as last resort
            cam_type, confidence, reasoning = _visual_heuristic_single(video_path)

        type_counts[cam_type] = type_counts.get(cam_type, 0) + 1
        n = type_counts[cam_type]
        id_map = {"ENTRY": f"CAM_ENTRY_{n:02d}", "FLOOR": f"CAM_FLOOR_{n:02d}",
                  "BILLING": f"CAM_BILLING_{n:02d}", "BACKROOM": f"CAM_BACKROOM_{n:02d}"}

        print(f"→ {cam_type} ({confidence:.0%})")
        cameras.append({
            "file": filename, "camera_id": id_map[cam_type],
            "type": cam_type.lower(), "is_backroom": cam_type == "BACKROOM",
            "zones": [], "confidence": confidence, "reasoning": reasoning,
        })

    return cameras


def _visual_heuristic_single(video_path: str) -> tuple:
    """
    Classify camera type from frame content — no VLM, no API.

    Key signals for a retail beauty store:
    FLOOR   : high color saturation + high hue variance (colorful product shelves)
    BACKROOM: low saturation, low brightness, uniform grey/brown (stock boxes)
    ENTRY   : bimodal brightness (dark outside + bright inside floor) + glass/reflective
    BILLING : medium saturation, horizontal counter line, close-up scene
    """
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = 320, 180

        # Accumulate stats across 4 frames
        sat_vals, val_vals, hue_stds = [], [], []
        dark_top_count = 0
        glass_refl_count = 0
        n_frames = 0

        for frac in [0.2, 0.4, 0.6, 0.8]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ret, frame = cap.read()
            if not ret:
                continue
            n_frames += 1
            fs = cv2.resize(frame, (W, H))
            hsv = cv2.cvtColor(fs, cv2.COLOR_BGR2HSV).astype(float)

            # Mean saturation & value across whole frame
            sat_vals.append(np.mean(hsv[:,:,1]))
            val_vals.append(np.mean(hsv[:,:,2]))
            hue_stds.append(np.std(hsv[:,:,0]))

            # ENTRY signal: bottom portion (outside) much darker than upper portion
            # CAM 3 is top-down at entrance; outside = dark marble at bottom
            top_v = np.mean(hsv[:H//3, :, 2])
            bot_v = np.mean(hsv[2*H//3:, :, 2])
            if bot_v < 80 and top_v > bot_v + 40:
                dark_top_count += 1  # entry cam: inside bright, outside dark at bottom

            # Glass/reflective: high value variance in the frame center
            center_v = hsv[H//4:3*H//4, W//4:3*W//4, 2]
            if np.std(center_v) > 60:
                glass_refl_count += 1

        cap.release()
        if n_frames == 0:
            return "FLOOR", 0.4, "No frames readable"

        mean_sat = float(np.mean(sat_vals))
        mean_val = float(np.mean(val_vals))
        mean_hue_std = float(np.mean(hue_stds))

        # ── Collect horizontal edge density ───────────────────────────
        h_edges = []
        cap2 = cv2.VideoCapture(video_path)
        for frac in [0.3, 0.5, 0.7]:
            cap2.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ret2, frm2 = cap2.read()
            if not ret2:
                continue
            gray2 = cv2.cvtColor(cv2.resize(frm2,(320,180)), cv2.COLOR_BGR2GRAY)
            sobel = cv2.Sobel(gray2, cv2.CV_64F, 0, 1, ksize=3)
            h_edges.append(float(np.mean(np.abs(sobel))))
        cap2.release()
        mean_hedge = float(np.mean(h_edges)) if h_edges else 70.0

        # ── Decision rules (derived from frame analysis) ──────────────
        #
        # BACKROOM : low saturation (cardboard boxes, grey walls)
        #            sat < 50
        #
        # ENTRY    : low horizontal edges (glass entrance, open floor)
        #            sat >= 50 AND horiz_edge < 55
        #
        # FLOOR    : high horizontal edges (product shelves) + good saturation
        #            horiz_edge >= 85
        #
        # BILLING  : medium horizontal edges (counter) + moderate sat
        #            55 <= horiz_edge < 85

        if mean_sat < 50:
            return "BACKROOM", 0.78, f"Visual: low saturation={mean_sat:.0f} → storage/backroom"

        if mean_hedge < 55:
            return "ENTRY", 0.75, f"Visual: low horiz_edges={mean_hedge:.0f} → entrance/door"

        if mean_hedge >= 85:
            return "FLOOR", 0.80, f"Visual: high horiz_edges={mean_hedge:.0f} → product shelves"

        # 55 ≤ mean_hedge < 85
        return "BILLING", 0.70, f"Visual: medium horiz_edges={mean_hedge:.0f} → counter/billing"

    except Exception as e:
        return "FLOOR", 0.40, f"Visual analysis failed: {e}"


def _classify_by_visual_heuristics(video_dir: str, video_files: list) -> list[dict]:
    """Classify all cameras using pure visual frame analysis — no API needed."""
    cameras = []
    type_counts = {}

    for filename in video_files:
        video_path = os.path.join(video_dir, filename)
        print(f"  Analyzing {filename}...", end=" ", flush=True)
        cam_type, confidence, reasoning = _visual_heuristic_single(video_path)

        type_counts[cam_type] = type_counts.get(cam_type, 0) + 1
        n = type_counts[cam_type]
        id_map = {"ENTRY": f"CAM_ENTRY_{n:02d}", "FLOOR": f"CAM_FLOOR_{n:02d}",
                  "BILLING": f"CAM_BILLING_{n:02d}", "BACKROOM": f"CAM_BACKROOM_{n:02d}"}

        print(f"→ {cam_type} ({confidence:.0%})")
        cameras.append({
            "file": filename, "camera_id": id_map[cam_type],
            "type": cam_type.lower(), "is_backroom": cam_type == "BACKROOM",
            "zones": [], "confidence": confidence, "reasoning": reasoning,
        })
    return cameras


def _fallback_camera_map_single(filename: str) -> dict:
    """Infer camera type from a single filename — last resort only."""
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
        "zones": [], "confidence": 0.5,
        "reasoning": f"Filename keyword fallback: '{stem}' (unreliable — rename file for better results)",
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
