"""Tests for RentSaathi vision spike (judge, highlight, compare)."""
import os
import tempfile
import cv2
import numpy as np
import pytest
from unittest.mock import patch

from app.config import settings
from app.vision.judge import judge_pair, _parse_referee_json, _strip_markdown_fences
from app.vision.highlight import highlight_diff
from app.vision.compare import compare_inspection


# ---------------------------------------------------------
# 1. Tests for judge.py parsing and LLM handling
# ---------------------------------------------------------

def test_strip_markdown_fences():
    raw_fenced = "```json\n{\"new_damage\": false}\n```"
    assert _strip_markdown_fences(raw_fenced) == '{"new_damage": false}'

    raw_bare_fences = "```\n{\"new_damage\": true}\n```"
    assert _strip_markdown_fences(raw_bare_fences) == '{"new_damage": true}'

    plain = "{\"new_damage\": false}"
    assert _strip_markdown_fences(plain) == plain


def test_parse_referee_json_valid():
    text = '{"new_damage": true, "description": "Dent on door", "location": "left panel", "confidence": 0.85, "photo_quality_ok": true}'
    result = _parse_referee_json(text)
    assert result is not None
    assert result["new_damage"] is True
    assert result["description"] == "Dent on door"
    assert result["location"] == "left panel"
    assert result["confidence"] == 0.85
    assert result["photo_quality_ok"] is True


def test_parse_referee_json_fenced_and_surrounded():
    text = 'Here is your verdict:\n```json\n{"new_damage": false, "description": "No damage", "location": "", "confidence": 0.99, "photo_quality_ok": true}\n```\nHope this helps.'
    result = _parse_referee_json(text)
    assert result is not None
    assert result["new_damage"] is False
    assert result["confidence"] == 0.99


def test_parse_referee_json_garbage():
    garbage = "I am unable to analyze this vehicle image because of low lighting."
    result = _parse_referee_json(garbage)
    assert result is None


def test_judge_pair_missing_api_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "")
    res = judge_pair("fake_before.jpg", "fake_after.jpg", "front")
    assert res["new_damage"] is False
    assert "LLM API key not configured" in res["description"]
    assert res["photo_quality_ok"] is False


def test_judge_pair_valid_json_mock(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "mock-test-key")
    mock_json = '{"new_damage": true, "description": "Deep scratch", "location": "rear fender", "confidence": 0.91, "photo_quality_ok": true}'
    with patch("app.vision.judge._call_gemini_vision", return_value=mock_json):
        res = judge_pair("fake_before.jpg", "fake_after.jpg", "back")
        assert res["new_damage"] is True
        assert res["description"] == "Deep scratch"
        assert res["location"] == "rear fender"
        assert res["confidence"] == 0.91
        assert res["photo_quality_ok"] is True


def test_judge_pair_fenced_json_mock(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "mock-test-key")
    mock_fenced = '```json\n{"new_damage": false, "description": "Clean scooter", "location": "", "confidence": 0.95, "photo_quality_ok": true}\n```'
    with patch("app.vision.judge._call_gemini_vision", return_value=mock_fenced):
        res = judge_pair("fake_before.jpg", "fake_after.jpg", "front")
        assert res["new_damage"] is False
        assert res["confidence"] == 0.95


def test_judge_pair_garbage_json_triggers_retry(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "mock-test-key")
    call_count = 0
    valid_after_retry = '{"new_damage": false, "description": "Clean", "location": "", "confidence": 0.88, "photo_quality_ok": true}'

    def mock_call(before, after, angle, prompt):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "This is garbage output from the model."
        return valid_after_retry

    with patch("app.vision.judge._call_gemini_vision", side_effect=mock_call):
        res = judge_pair("fake_before.jpg", "fake_after.jpg", "left")
        assert call_count == 2
        assert res["new_damage"] is False
        assert res["confidence"] == 0.88


def test_judge_pair_garbage_json_exhausts_retry_fallback(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "mock-test-key")
    with patch("app.vision.judge._call_gemini_vision", return_value="Unparseable garbage on both calls"):
        res = judge_pair("fake_before.jpg", "fake_after.jpg", "right")
        assert res["new_damage"] is False
        assert res["confidence"] == 0.0
        assert "Failed to parse referee response" in res["description"]
        assert res["photo_quality_ok"] is False


# ---------------------------------------------------------
# 2. Tests for highlight.py on synthetic images
# ---------------------------------------------------------

def _generate_synthetic_image_pair():
    """Generate two synthetic images with plenty of features and a localized difference."""
    np.random.seed(42)
    img_before = np.full((400, 400, 3), 200, dtype=np.uint8)

    # Add corner and grid feature points for ORB
    for x in range(30, 370, 25):
        for y in range(30, 370, 25):
            cv2.rectangle(img_before, (x, y), (x + 10, y + 10), (int((x*3)%255), int((y*2)%255), 100), -1)

    # Return photo with slight transformation and damage
    img_after = img_before.copy()
    # Add significant damage mark (bright red + dark patch)
    cv2.rectangle(img_after, (150, 150), (220, 220), (0, 0, 255), -1)

    return img_before, img_after


def test_highlight_diff_detected_box():
    img_before, img_after = _generate_synthetic_image_pair()

    with tempfile.TemporaryDirectory() as tmpdir:
        before_path = os.path.join(tmpdir, "before.jpg")
        after_path = os.path.join(tmpdir, "after.jpg")
        out_path = os.path.join(tmpdir, "diff.jpg")

        cv2.imwrite(before_path, img_before)
        cv2.imwrite(after_path, img_after)

        box = highlight_diff(before_path, after_path, out_path)

        assert box is not None
        x, y, w, h = box
        assert w > 0 and h > 0
        assert os.path.exists(out_path)

        # Output image should have been marked
        saved = cv2.imread(out_path)
        assert saved is not None
        assert saved.shape == img_after.shape


def test_highlight_diff_under_25_matches():
    # Two featureless images that cannot be matched
    img1 = np.zeros((300, 300, 3), dtype=np.uint8)
    img2 = np.ones((300, 300, 3), dtype=np.uint8) * 255

    with tempfile.TemporaryDirectory() as tmpdir:
        before_path = os.path.join(tmpdir, "before_blank.jpg")
        after_path = os.path.join(tmpdir, "after_blank.jpg")
        out_path = os.path.join(tmpdir, "side_by_side.jpg")

        cv2.imwrite(before_path, img1)
        cv2.imwrite(after_path, img2)

        box = highlight_diff(before_path, after_path, out_path)

        # Must return None and save side-by-side
        assert box is None
        assert os.path.exists(out_path)
        saved = cv2.imread(out_path)
        assert saved is not None
        # Side-by-side width should be approximately w1 + w2 = 600
        assert saved.shape[1] >= 590


# ---------------------------------------------------------
# 3. Tests for compare.py
# ---------------------------------------------------------

def test_compare_inspection_pipeline(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "mock-test-key")

    mock_responses = {
        "front": {"new_damage": False, "description": "OK", "location": "", "confidence": 0.95, "photo_quality_ok": True},
        "left": {"new_damage": True, "description": "Scratch", "location": "left", "confidence": 0.90, "photo_quality_ok": True},
    }

    def mock_judge(before, after, angle):
        return mock_responses.get(angle, {"new_damage": False, "description": "", "location": "", "confidence": 0.5, "photo_quality_ok": True})

    with patch("app.vision.compare.judge_pair", side_effect=mock_judge), \
         patch("app.vision.compare.highlight_diff", return_value=(10, 10, 50, 50)):

        pairs = [
            ("front", "fake_front_b.jpg", "fake_front_a.jpg"),
            ("left", "fake_left_b.jpg", "fake_left_a.jpg"),
        ]

        result = compare_inspection(pairs)
        assert result["overall_new_damage"] is True
        assert result["overall_confidence"] == 0.90
        assert len(result["angles"]) == 2
        assert len(result["raw"]) == 2
