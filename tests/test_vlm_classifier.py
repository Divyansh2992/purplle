# PROMPT: "Write pytest tests for a VLM-based staff classifier module. The module has:
# classify_staff_vlm(frame, bbox, client, fallback_hsv_result) → (bool, float)
# identify_zone_vlm(frame, client, known_zones) → (str|None, float)
# StaffClassifierCache.classify(tid, frame, bbox, frame_idx, hsv_result) → (bool, float)
# Test: when client=None (no API key), falls back to HSV result with confidence 0.6;
# cache returns same result within RECHECK_FRAMES; cache re-evaluates after RECHECK_FRAMES;
# identify_zone_vlm returns None when client=None; valid zone names pass through;
# unknown zone names return None; graceful degradation never raises exceptions."
#
# CHANGES MADE: Removed any real API calls — all tests mock the client.
# Added test that pipeline works end-to-end with VLM disabled (no API key).
# Confirmed StaffClassifierCache.vlm_available=False when client=None.

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../pipeline"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def blank_frame(h=100, w=80):
    return np.zeros((h, w, 3), dtype=np.uint8)


def dummy_bbox():
    return [10, 10, 70, 90]


class MockGeminiClient:
    """Simulates Google Gemini client."""
    def __init__(self, response_text="STAFF"):
        self.response_text = response_text
        self.call_count = 0

    @property
    def models(self):
        return self

    def generate_content(self, **kwargs):
        self.call_count += 1

        class Response:
            def __init__(self, text):
                self.text = text

        return Response(self.response_text)


class MockGroqClient:
    """Simulates Groq client."""
    def __init__(self, response_text="STAFF"):
        self.response_text = response_text
        self.call_count = 0

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.call_count += 1

        class Choice:
            class Message:
                def __init__(self, text):
                    self.content = text
            def __init__(self, text):
                self.message = self.Message(text)

        class Response:
            def __init__(self, text):
                self.choices = [Choice(text)]

        return Response(self.response_text)


# Alias for backward compatibility in tests
MockClient = MockGeminiClient


# ── classify_staff_vlm ───────────────────────────────────────────────────────

def test_no_client_falls_back_to_hsv_true():
    from vlm_classifier import classify_staff_vlm
    is_staff, conf = classify_staff_vlm(blank_frame(), dummy_bbox(), client=None, fallback_hsv_result=True)
    assert is_staff is True
    assert conf == pytest.approx(0.6)


def test_no_client_falls_back_to_hsv_false():
    from vlm_classifier import classify_staff_vlm
    is_staff, conf = classify_staff_vlm(blank_frame(), dummy_bbox(), client=None, fallback_hsv_result=False)
    assert is_staff is False


def test_groq_staff_response_parsed_correctly():
    from vlm_classifier import classify_staff_groq
    client = MockGroqClient("STAFF")
    is_staff, conf = classify_staff_groq(blank_frame(), dummy_bbox(), client=client)
    assert is_staff is True
    assert conf > 0.8


def test_groq_customer_response_parsed_correctly():
    from vlm_classifier import classify_staff_groq
    client = MockGroqClient("CUSTOMER")
    is_staff, conf = classify_staff_groq(blank_frame(), dummy_bbox(), client=client)
    assert is_staff is False
    assert conf > 0.8


def test_gemini_staff_response_parsed_correctly():
    from vlm_classifier import classify_staff_gemini
    client = MockGeminiClient("STAFF")
    is_staff, conf = classify_staff_gemini(blank_frame(), dummy_bbox(), client=client)
    assert is_staff is True
    assert conf > 0.8


def test_vlm_unified_prefers_groq_over_gemini():
    """Groq should be used when both are available."""
    from vlm_classifier import classify_staff_vlm
    groq = MockGroqClient("STAFF")
    gemini = MockGeminiClient("CUSTOMER")
    is_staff, _ = classify_staff_vlm(blank_frame(), dummy_bbox(),
                                      groq_client=groq, gemini_client=gemini)
    assert is_staff is True      # Groq said STAFF
    assert groq.call_count == 1
    assert gemini.call_count == 0  # Gemini not called


def test_vlm_empty_bbox_returns_fallback():
    from vlm_classifier import classify_staff_vlm
    is_staff, conf = classify_staff_vlm(blank_frame(), [0, 0, 0, 0], client=None, fallback_hsv_result=True)
    assert is_staff is True


# ── identify_zone_vlm ─────────────────────────────────────────────────────────

def test_no_client_returns_none():
    from vlm_classifier import identify_zone_vlm
    zone, conf = identify_zone_vlm(blank_frame(), client=None)
    assert zone is None
    assert conf == 0.0


def test_known_zone_returned():
    from vlm_classifier import identify_zone_vlm
    client = MockClient("FACES_CANADA")
    zones = ["FACES_CANADA", "SWISS_BEAUTY", "LAKME"]
    zone, conf = identify_zone_vlm(blank_frame(), client=client, known_zones=zones)
    assert zone == "FACES_CANADA"
    assert conf > 0.8


def test_unknown_response_returns_none():
    from vlm_classifier import identify_zone_vlm
    client = MockClient("UNKNOWN")
    zone, conf = identify_zone_vlm(blank_frame(), client=client)
    assert zone is None


def test_zone_not_in_known_list_returns_none():
    from vlm_classifier import identify_zone_vlm
    client = MockClient("RANDOM_ZONE")
    zone, conf = identify_zone_vlm(blank_frame(), client=client, known_zones=["FACES_CANADA"])
    assert zone is None


# ── StaffClassifierCache ─────────────────────────────────────────────────────

def test_cache_vlm_unavailable_without_api_key(monkeypatch):
    # Remove both Groq and Gemini keys so VLM is truly unavailable
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import importlib, vlm_classifier
    importlib.reload(vlm_classifier)
    cache = vlm_classifier.StaffClassifierCache()
    assert cache.vlm_available is False


def test_cache_falls_back_when_no_vlm(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import importlib, vlm_classifier
    importlib.reload(vlm_classifier)
    cache = vlm_classifier.StaffClassifierCache()
    is_staff, conf = cache.classify(42, blank_frame(), dummy_bbox(), frame_idx=0, hsv_result=True)
    assert is_staff is True
    assert conf == pytest.approx(0.65)


def test_cache_reuses_result_within_recheck_window(monkeypatch):
    """VLM should only be called once per track within RECHECK_FRAMES."""
    import importlib, vlm_classifier
    importlib.reload(vlm_classifier)
    mock = MockGroqClient("STAFF")
    cache = vlm_classifier.StaffClassifierCache()
    cache._groq = mock
    cache._gemini = None

    # First call: hits VLM
    cache.classify(1, blank_frame(), dummy_bbox(), frame_idx=0, hsv_result=False)
    # Second call within window: should NOT hit VLM
    cache.classify(1, blank_frame(), dummy_bbox(), frame_idx=50, hsv_result=False)
    assert mock.call_count == 1


def test_cache_rechecks_after_window(monkeypatch):
    """VLM should be called again after RECHECK_FRAMES."""
    import importlib, vlm_classifier
    importlib.reload(vlm_classifier)
    mock = MockGroqClient("STAFF")
    cache = vlm_classifier.StaffClassifierCache()
    cache._groq = mock
    cache._gemini = None

    cache.classify(1, blank_frame(), dummy_bbox(), frame_idx=0, hsv_result=False)
    cache.classify(1, blank_frame(), dummy_bbox(),
                   frame_idx=vlm_classifier.StaffClassifierCache.RECHECK_FRAMES + 1,
                   hsv_result=False)
    assert mock.call_count == 2


def test_pipeline_never_raises_on_vlm_exception(monkeypatch):
    """If VLM throws, fallback silently to HSV — never crash the pipeline."""
    import importlib, vlm_classifier
    importlib.reload(vlm_classifier)

    class BrokenClient:
        @property
        def chat(self): return self
        @property
        def completions(self): return self
        def create(self, **kwargs):
            raise RuntimeError("API timeout")

    is_staff, conf = vlm_classifier.classify_staff_groq(
        blank_frame(), dummy_bbox(), client=BrokenClient(), fallback_hsv_result=True
    )
    assert is_staff is True  # fallback
    assert conf == pytest.approx(0.6)
