"""
Age and gender prediction from person bounding box crops.
Uses Groq Llama 4 Scout vision — fast and generous free tier.

Falls back to neutral defaults if API unavailable.
Cached per track_id for RECHECK_FRAMES frames to limit API calls.
"""

import base64
import os

import cv2
import numpy as np


GROQ_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"
RECHECK_FRAMES = 90    # re-predict every ~3s at 30fps — improves accuracy as more body visible


AGE_GENDER_PROMPT = """You are analyzing a person in a CCTV frame from a retail beauty store.

Look at the FULL person in this image and predict:
1. Gender: Male (M) or Female (F).
   - Even if face is not clearly visible, use body shape, clothing style, hair length, and accessories to infer gender.
   - Women in Indian retail stores often wear sarees, salwar suits, or carry handbags.
   - Only say Unknown if genuinely impossible to determine.
2. Age: Estimate as a single integer (e.g. 28). Use body proportions and visible features.
3. Is face hidden: true ONLY if completely obscured (mask, turned fully away). False if partially visible.

Respond with EXACTLY this JSON format (no explanation):
{"gender": "F", "age": 28, "face_hidden": false}"""


def _crop_person(frame: np.ndarray, bbox) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pad = 5
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
    return frame[y1:y2, x1:x2]


def _to_b64(img: np.ndarray, max_dim: int = 256) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buf.tobytes()).decode()


def _parse_response(text: str) -> dict:
    import re, json
    text = re.sub(r"```(?:json)?", "", text).strip().strip("`")
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r'\{.*?\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {"gender": "Unknown", "age": -1, "face_hidden": True}


def predict_age_gender_groq(
    frame: np.ndarray,
    bbox,
    client=None,
) -> tuple[str, int | None, bool]:
    """
    Returns (gender: str, age: int|None, face_hidden: bool).
    gender: "M" | "F" | "Unknown"
    """
    if client is None:
        try:
            from groq import Groq
            key = os.getenv("GROQ_API_KEY")
            if not key:
                return "Unknown", None, False
            client = Groq(api_key=key)
        except ImportError:
            return "Unknown", None, False

    crop = _crop_person(frame, bbox)
    if crop.size == 0:
        return "Unknown", None, True

    try:
        img_b64 = _to_b64(crop)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": AGE_GENDER_PROMPT},
                ],
            }],
            max_tokens=50,
        )
        result = _parse_response(response.choices[0].message.content)
        gender      = result.get("gender", "Unknown")
        age         = result.get("age", -1)
        face_hidden = result.get("face_hidden", False)

        if gender not in ("M", "F"):
            gender = "Unknown"
        if not isinstance(age, int) or age < 0:
            age = None

        return gender, age, bool(face_hidden)
    except Exception:
        return "Unknown", None, False


class AgeGenderCache:
    """Cache age/gender predictions per track_id."""

    def __init__(self):
        self._cache: dict[int, tuple[str, int | None, bool, int]] = {}
        self._client = None
        key = os.getenv("GROQ_API_KEY")
        if key:
            try:
                from groq import Groq
                self._client = Groq(api_key=key)
                print("  ✓ Age/gender predictor: Groq Llama 4 Scout")
            except Exception:
                pass
        if not self._client:
            print("  ⚠ Age/gender predictor: disabled (set GROQ_API_KEY)")

    def predict(
        self,
        tid: int,
        frame: np.ndarray,
        bbox,
        frame_idx: int,
    ) -> tuple[str, int | None, bool]:
        """Returns (gender, age, face_hidden)."""
        cached = self._cache.get(tid)
        if cached and (frame_idx - cached[3]) < RECHECK_FRAMES:
            return cached[0], cached[1], cached[2]

        if self._client:
            gender, age, face_hidden = predict_age_gender_groq(frame, bbox, self._client)
        else:
            gender, age, face_hidden = "Unknown", None, False

        self._cache[tid] = (gender, age, face_hidden, frame_idx)
        return gender, age, face_hidden
