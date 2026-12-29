"""Unit tests for tools/voice_detector.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from core.router import route_media
from tools.base import validate_tool_result
from tools.voice_detector import extract_voice_timeline, run_voice_detector


def test_voice_detector_on_multiwindow_audio(tmp_media_dir: Path) -> None:
    # Create a 9-second speech-like clip (> two 4s windows + leading/trailing silence)
    sr = 16000
    silence = np.zeros(int(0.6 * sr), dtype=np.float32)
    t = np.linspace(0.0, 9.0, int(9.0 * sr), endpoint=False)
    env = np.maximum(0.05, np.sin(2 * np.pi * 2.2 * t))
    sig = env * (
        0.35 * np.sin(2 * np.pi * 155 * t)
        + 0.22 * np.sin(2 * np.pi * 520 * t)
        + 0.12 * np.sin(2 * np.pi * 1350 * t)
    )
    full = np.concatenate([silence, sig.astype(np.float32), silence])
    wav = tmp_media_dir / "long_voice.wav"
    sf.write(str(wav), np.clip(full, -0.95, 0.95), sr, subtype="PCM_16")

    ctx = route_media(wav)
    res = run_voice_detector(ctx)
    validate_tool_result(res)
    assert res["tool"] == "voice_detector"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["ood_score"] is not None and 0.0 <= res["ood_score"] <= 1.0
    assert res["heatmap_path"] and Path(res["heatmap_path"]).exists()

    parsed = extract_voice_timeline(res)
    assert len(parsed["timeline"]) >= 2
    assert all(0.0 <= item["score"] <= 1.0 for item in parsed["timeline"])


def test_voice_detector_skips_silent(sample_silent_wav_path: Path) -> None:
    ctx = route_media(sample_silent_wav_path)
    res = run_voice_detector(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False
    assert res["heatmap_path"] is None


def test_voice_detector_skips_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_voice_detector(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False
