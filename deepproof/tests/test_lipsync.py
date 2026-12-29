"""Unit tests for tools/lipsync.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from skimage import data as skdata

from core.router import get_ffmpeg_executable, route_media
from tools.base import validate_tool_result
from tools.lipsync import run_lipsync_check


def test_lipsync_skips_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_lipsync_check(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False


def test_lipsync_skips_silent_video(sample_video_silent_path: Path) -> None:
    ctx = route_media(sample_video_silent_path)
    res = run_lipsync_check(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False


def test_lipsync_with_talking_face_video(tmp_media_dir: Path) -> None:
    ffmpeg = get_ffmpeg_executable()
    assert ffmpeg, "ffmpeg binary required for test muxing"

    astro_rgb = skdata.astronaut()
    astro_bgr = cv2.cvtColor(astro_rgb, cv2.COLOR_RGB2BGR)
    h, w = astro_bgr.shape[:2]

    fps = 16.0
    duration = 1.5
    n_frames = int(fps * duration)
    raw_vid = tmp_media_dir / "face_no_audio.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = astro_bgr.copy()
        # Modulate lower mouth darkness synchronously with 3 Hz speech bursts
        amp = max(0.0, np.sin(2 * np.pi * 3.0 * (i / fps)))
        gap = int(2 + 6 * amp)
        cv2.ellipse(frame, (220, 178), (12, gap), 0, 0, 360, (35, 25, 30), -1)
        writer.write(frame)
    writer.release()

    sr = 16000
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    env = np.maximum(0.0, np.sin(2 * np.pi * 3.0 * t))
    wav = (env * 0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav_path = tmp_media_dir / "speech_burst.wav"
    sf.write(str(wav_path), wav, sr, subtype="PCM_16")

    muxed_vid = tmp_media_dir / "talking_face.mp4"
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_vid),
            "-i",
            str(wav_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(muxed_vid),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0 and muxed_vid.exists()

    ctx = route_media(muxed_vid, num_frames=12)
    assert ctx.has_audio is True
    res = run_lipsync_check(ctx)
    validate_tool_result(res)
    assert res["tool"] == "lipsync"
    assert res["applicable"] is True
    assert 0.0 <= res["fake_score"] <= 1.0
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["heatmap_path"] and Path(res["heatmap_path"]).exists()

