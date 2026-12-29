"""Unit tests for tools/physics_checker.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage import data as skdata

from core.router import route_media
from tools.base import validate_tool_result
from tools.physics_checker import run_physics_checker


def test_physics_checker_on_real_face(tmp_media_dir: Path) -> None:
    astro = skdata.astronaut()
    p = tmp_media_dir / "astronaut_face.png"
    Image.fromarray(astro).save(p, format="PNG")

    ctx = route_media(p)
    res = run_physics_checker(ctx)
    validate_tool_result(res)
    assert res["tool"] == "physics_checker"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["heatmap_path"] and Path(res["heatmap_path"]).exists()
    assert len(res["regions"]) >= 1
    assert any("mediapipe" in e.lower() or "opencv_haar" in e.lower() for e in res["evidence"])


def test_physics_checker_no_face(tmp_media_dir: Path) -> None:
    arr = np.full((192, 192, 3), 120, dtype=np.uint8)
    p = tmp_media_dir / "blank.png"
    Image.fromarray(arr).save(p, format="PNG")

    ctx = route_media(p)
    res = run_physics_checker(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False


def test_physics_checker_skips_audio(sample_audio_wav_path: Path) -> None:
    ctx = route_media(sample_audio_wav_path)
    res = run_physics_checker(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False

