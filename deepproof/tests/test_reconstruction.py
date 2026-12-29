"""Unit tests for tools/reconstruction.py."""

from __future__ import annotations

from pathlib import Path

from core.router import route_media
from tools.base import validate_tool_result
from tools.reconstruction import run_reconstruction_test


def test_reconstruction_on_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_reconstruction_test(ctx)
    validate_tool_result(res)
    assert res["tool"] == "reconstruction"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["heatmap_path"] and Path(res["heatmap_path"]).exists()
    assert len(res["evidence"]) >= 3


def test_reconstruction_skips_audio(sample_audio_wav_path: Path) -> None:
    ctx = route_media(sample_audio_wav_path)
    res = run_reconstruction_test(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False
    assert res["heatmap_path"] is None

