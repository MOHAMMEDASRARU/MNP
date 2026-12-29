"""Unit tests for tools/image_detector.py."""

from __future__ import annotations

from pathlib import Path

from core.router import route_media
from tools.base import validate_tool_result
from tools.image_detector import run_image_detector


def test_image_detector_on_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_image_detector(ctx)
    validate_tool_result(res)
    assert res["tool"] == "image_detector"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["ood_score"] is not None and 0.0 <= res["ood_score"] <= 1.0
    assert res["heatmap_path"] and Path(res["heatmap_path"]).exists()


def test_image_detector_skips_audio(sample_audio_wav_path: Path) -> None:
    ctx = route_media(sample_audio_wav_path)
    res = run_image_detector(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False
    assert res["heatmap_path"] is None

