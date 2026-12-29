"""Unit tests for tools/metadata.py."""

from __future__ import annotations

from pathlib import Path

from core.router import route_media
from tools.base import validate_tool_result
from tools.metadata import run_metadata_check


def test_metadata_clean_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_metadata_check(ctx)
    validate_tool_result(res)
    assert res["tool"] == "metadata"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert any("SHA-256" in e for e in res["evidence"])


def test_metadata_ai_tagged_image(sample_ai_tagged_image_path: Path) -> None:
    ctx = route_media(sample_ai_tagged_image_path)
    res = run_metadata_check(ctx)
    validate_tool_result(res)
    assert res["applicable"] is True
    assert res["fake_score"] >= 0.85
    assert res["confidence"] >= 0.80
    assert any("generator metadata" in e.lower() for e in res["evidence"])

