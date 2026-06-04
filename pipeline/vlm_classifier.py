"""
VLM-based classification — uses Groq (Llama 4 Scout) for staff detection,
Gemini (gemini-2.5-flash) for camera classification.

Why split:
  - Staff detection: called 100s of times per video → needs high rate limits
    Groq: 14,400 req/day free  vs  Gemini: 20 req/day free
  - Camera classification: called once per session (5 cameras)
    Gemini: best vision quality for matching store map to camera frames

Set environment variables:
  GROQ_API_KEY=<your_groq_key>       for staff detection (primary)
  GEMINI_API_KEY=<your_gemini_key>   for camera classification + staff fallback

Prompts and evaluation notes are in docs/DESIGN.md and docs/CHOICES.md.
"""

import base64
import os
from typing import Optional

import cv2
import numpy as np


GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL   = "meta-llama/llama-4-scout-17b-16e-instruct"   # vision + 14.4k req/day free


# ── Client factories ──────────────────────────────────────────────────────────

def _get_groq_client():
    """Groq client — used for staff detection (high volume, generous rate limits)."""
    try:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return None
        return Groq(api_key=api_key)
    except ImportError:
        return None
    except Exception:
        return None


def _get_gemini_client():
    """Gemini client — used for camera classification and as staff detection fallback."""
    try:
        from google import genai
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        return genai.Client(api_key=api_key)
    except ImportError:
        return None
    except Exception:
        return None


# ── Image helpers ─────────────────────────────────────────────────────────────

def _frame_to_b64(img: np.ndarray, max_dim: int = 512) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode()


def _frame_to_bytes(img: np.ndarray, max_dim: int = 512) -> bytes:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


def _crop_person(frame: np.ndarray, bbox) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pad = 10
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
    return frame[y1:y2, x1:x2]


# ── Staff classification prompts ──────────────────────────────────────────────

STAFF_PROMPT_TEMPLATE = """You are analyzing a cropped image of ONE person from a retail store CCTV camera.

The camera looks from above or at an angle. Determine: STAFF or CUSTOMER.

STRONG STAFF indicators (any one is enough):
- Wearing a {uniform_color} top/shirt (the staff uniform color for this store)
- Standing BEHIND a counter or cash desk
- Facing the counter while standing still (serving position)
- Holding a barcode scanner or POS device

STRONG CUSTOMER indicators:
- Wearing casual everyday clothes (jeans, dress, varied colors NOT {uniform_color})
- Carrying a personal bag, handbag, or shopping bag
- Browsing shelves or looking at products

Note: From above, you may only see the top of the head and shoulders.
If the visible clothing is clearly {uniform_color} → STAFF.
If clothing is a different color → CUSTOMER.
If unclear → CUSTOMER.

Respond with EXACTLY one word: STAFF or CUSTOMER."""

# Default prompt if uniform color unknown
STAFF_PROMPT = STAFF_PROMPT_TEMPLATE.format(uniform_color="uniform-colored")


# ── Detect staff uniform color from a frame (Gemini, called once per store) ──

KNOWN_COLORS = [
    "PINK", "RED", "BLUE", "DARK BLUE", "NAVY", "GREEN", "YELLOW",
    "ORANGE", "PURPLE", "WHITE", "BLACK", "GREY", "GRAY", "BROWN",
    "MAROON", "TEAL", "MAGENTA", "CORAL"
]


def _extract_color(text: str) -> str | None:
    """Extract a known color word from a potentially verbose response."""
    import re
    text_up = text.upper()
    # Try exact known colors first (longest first to prefer DARK BLUE over BLUE)
    for color in sorted(KNOWN_COLORS, key=len, reverse=True):
        if re.search(r'\b' + re.escape(color) + r'\b', text_up):
            return color
    return None


def detect_uniform_color(
    frames: list[np.ndarray],
    gemini_client=None,
) -> str:
    """
    Ask Gemini what color the staff uniform is.
    Tries multiple frames and returns the most commonly detected color.
    Falls back to 'uniform-colored' if staff not visible or no API.
    """
    if gemini_client is None:
        gemini_client = _get_gemini_client()
    if gemini_client is None:
        return "uniform-colored"

    prompt = (
        "Look at this retail store CCTV frame carefully.\n"
        "Are there any staff members visible? (Staff = people working behind a counter, "
        "serving customers, organizing shelves, or wearing matching uniforms.)\n"
        "If YES: what color is their uniform? Reply with just the color word (e.g. PINK, BLACK, BLUE).\n"
        "If NO staff visible: reply with exactly: NONE\n"
        "Reply with one or two words only."
    )

    color_votes = []
    for frame in frames[:3]:  # try up to 3 frames
        try:
            from google.genai import types
            img_bytes = _frame_to_bytes(frame, 512)
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
            )
            text = response.text.strip().upper()
            if "NONE" in text or "NO STAFF" in text:
                continue
            color = _extract_color(text)
            if color:
                color_votes.append(color)
        except Exception:
            continue

    if color_votes:
        # Most common color wins
        from collections import Counter
        color = Counter(color_votes).most_common(1)[0][0]
        print(f"  ✓ Staff uniform color detected: {color}")
        return color

    print("  ℹ Staff uniform: not detected in sampled frames — using generic prompt")
    return "uniform-colored"


# ── Staff detection via Groq (Llama 4 Scout) — PRIMARY ───────────────────────

def classify_staff_groq(
    frame: np.ndarray,
    bbox,
    client=None,
    fallback_hsv_result: bool = False,
    staff_prompt: str | None = None,
) -> tuple[bool, float]:
    """
    Staff classification using Groq Llama 4 Scout.
    14,400 req/day free — suitable for per-track classification during video processing.
    Returns (is_staff: bool, confidence: float).
    """
    if client is None:
        client = _get_groq_client()
    if client is None:
        return fallback_hsv_result, 0.6

    crop = _crop_person(frame, bbox)
    if crop.size == 0:
        return fallback_hsv_result, 0.5

    try:
        img_b64 = _frame_to_b64(crop)
        prompt = staff_prompt or STAFF_PROMPT
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
            max_tokens=10,
        )
        answer = response.choices[0].message.content.strip().upper()
        is_staff = "STAFF" in answer and "CUSTOMER" not in answer
        return is_staff, 0.90
    except Exception:
        return fallback_hsv_result, 0.6


# ── Staff detection via Gemini — FALLBACK ────────────────────────────────────

def classify_staff_gemini(
    frame: np.ndarray,
    bbox,
    client=None,
    fallback_hsv_result: bool = False,
) -> tuple[bool, float]:
    """
    Staff classification using Gemini — fallback when Groq unavailable.
    Best quality but only 20 req/day on free tier.
    """
    if client is None:
        client = _get_gemini_client()
    if client is None:
        return fallback_hsv_result, 0.6

    crop = _crop_person(frame, bbox)
    if crop.size == 0:
        return fallback_hsv_result, 0.5

    try:
        from google.genai import types
        img_bytes = _frame_to_bytes(crop)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                STAFF_PROMPT,
            ],
        )
        answer = response.text.strip().upper()
        is_staff = "STAFF" in answer and "CUSTOMER" not in answer
        return is_staff, 0.92
    except Exception:
        return fallback_hsv_result, 0.6


# ── Unified staff classifier (tries Groq first, then Gemini, then HSV) ───────

def classify_staff_vlm(
    frame: np.ndarray,
    bbox,
    client=None,
    fallback_hsv_result: bool = False,
    groq_client=None,
    gemini_client=None,
    staff_prompt: str | None = None,
) -> tuple[bool, float]:
    """
    Unified staff classifier:
      1. Try Groq Llama 4 Scout (best rate limits, store-specific prompt)
      2. Fall back to Gemini (best quality)
      3. Fall back to HSV heuristic
    """
    if groq_client is None:
        groq_client = _get_groq_client()
    if groq_client is not None:
        return classify_staff_groq(frame, bbox, groq_client, fallback_hsv_result, staff_prompt)

    if gemini_client is None:
        gemini_client = _get_gemini_client()
    if gemini_client is not None:
        return classify_staff_gemini(frame, bbox, gemini_client, fallback_hsv_result)

    return fallback_hsv_result, 0.6


# ── Zone identification (Gemini only — vision quality matters here) ───────────

ZONE_PROMPT = """You are analyzing a CCTV frame from a retail beauty store (Purplle, Brigade Road, Bangalore).

Known product zones in this store:
SWISS_BEAUTY, FACES_CANADA, LAKME, MAYBELLINE, THE_FACE_SHOP, GOOD_VIBES,
DERMDOC_MINIMALIST, AQUALOGICA_LAKME_SKIN, ACCESSORIES, FRAGRANCE, NAIL_UNIT,
MAKEUP_UNIT, BILLING_QUEUE, FOH

Look at the products visible in the background shelves.
Which zone does this camera frame primarily show?

Respond with EXACTLY one zone name. If unclear, respond: UNKNOWN"""


def identify_zone_vlm(
    frame: np.ndarray,
    client=None,
    known_zones: list[str] | None = None,
) -> tuple[str | None, float]:
    """Zone identification using Gemini (one-time, quality matters more than rate limits)."""
    if client is None:
        client = _get_gemini_client()
    if client is None:
        return None, 0.0

    try:
        from google.genai import types
        import re
        img_bytes = _frame_to_bytes(frame, max_dim=768)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                ZONE_PROMPT,
            ],
        )
        zone = response.text.strip().upper().replace(" ", "_")
        if zone == "UNKNOWN":
            return None, 0.5
        if known_zones and zone not in known_zones:
            for kz in known_zones:
                if zone in kz or kz in zone:
                    return kz, 0.75
            return None, 0.5
        return zone, 0.90
    except Exception:
        return None, 0.0


# ── Cached staff classifier ───────────────────────────────────────────────────

class StaffClassifierCache:
    """
    Caches VLM staff decisions per track_id.
    Uses Groq (primary) → Gemini (fallback) → HSV (last resort).
    Re-evaluates at most once every RECHECK_FRAMES (~5s at 30fps).
    Auto-detects staff uniform color from first frame using Gemini.
    """
    RECHECK_FRAMES = 150

    def __init__(self, sample_frames: list | None = None):
        self._cache: dict[int, tuple[bool, float, int]] = {}
        self._groq   = _get_groq_client()
        self._gemini = _get_gemini_client()
        self._staff_prompt = STAFF_PROMPT  # default

        # Auto-detect uniform color from sampled frames
        if sample_frames and self._gemini is not None:
            color = detect_uniform_color(sample_frames, self._gemini)
            if color and color != "uniform-colored":
                self._staff_prompt = STAFF_PROMPT_TEMPLATE.format(uniform_color=color)

        if self._groq:
            print(f"  ✓ Staff classifier: Groq ({GROQ_MODEL}) — 14,400 req/day")
        elif self._gemini:
            print(f"  ✓ Staff classifier: Gemini ({GEMINI_MODEL}) — 20 req/day")
        else:
            print("  ⚠ Staff classifier: HSV heuristic only (no API key found)")
            print("    Set GROQ_API_KEY for best results")

    def classify(
        self,
        tid: int,
        frame: np.ndarray,
        bbox,
        frame_idx: int,
        hsv_result: bool,
    ) -> tuple[bool, float]:
        if not self._groq and not self._gemini:
            return hsv_result, 0.65

        cached = self._cache.get(tid)
        if cached and (frame_idx - cached[2]) < self.RECHECK_FRAMES:
            return cached[0], cached[1]

        is_staff, conf = classify_staff_vlm(
            frame, bbox,
            fallback_hsv_result=hsv_result,
            groq_client=self._groq,
            gemini_client=self._gemini,
            staff_prompt=self._staff_prompt,
        )
        self._cache[tid] = (is_staff, conf, frame_idx)
        return is_staff, conf

    @property
    def vlm_available(self) -> bool:
        return self._groq is not None or self._gemini is not None
