"""Shared pytest fixtures generating synthetic sample media for DeepProof-GenAI tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
from PIL import Image, PngImagePlugin

# Ensure deepproof package root is importable
DEEPPROOF_ROOT = Path(__file__).resolve().parent.parent
if str(DEEPPROOF_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPPROOF_ROOT))


@pytest.fixture
def tmp_media_dir(tmp_path: Path) -> Path:
    """Return a clean temporary directory for synthetic media test inputs."""
    d = tmp_path / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def sample_image_path(tmp_media_dir: Path) -> Path:
    """Create a realistic structured RGB test image (with natural texture and bright face-like ellipse)."""
    rng = np.random.default_rng(42)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack(
        [
            80 + 40 * np.sin(xx / 35.0) + rng.normal(0, 6, (h, w)),
            100 + 35 * np.cos(yy / 40.0) + rng.normal(0, 6, (h, w)),
            130 + 30 * np.sin((xx + yy) / 50.0) + rng.normal(0, 6, (h, w)),
        ],
        axis=-1,
    )
    img = np.clip(bg, 0, 255).astype(np.uint8)
    # Draw simple portrait-like textured ellipse
    cv2.ellipse(img, (128, 128), (52, 68), 0, 0, 360, (195, 160, 140), -1)
    cv2.circle(img, (108, 112), 8, (40, 35, 35), -1)
    cv2.circle(img, (148, 112), 8, (40, 35, 35), -1)
    cv2.circle(img, (106, 110), 2, (250, 250, 250), -1)
    cv2.circle(img, (146, 110), 2, (250, 250, 250), -1)
    cv2.ellipse(img, (128, 152), (18, 7), 0, 0, 360, (150, 85, 85), -1)

    out = tmp_media_dir / "sample_face.png"
    Image.fromarray(img).save(out, format="PNG")
    return out


@pytest.fixture
def sample_ai_tagged_image_path(tmp_media_dir: Path) -> Path:
    """Create a PNG image containing Stable Diffusion / A1111 generation metadata."""
    img = np.full((192, 192, 3), 128, dtype=np.uint8)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "a portrait photo\nSteps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7")
    meta.add_text("Software", "ComfyUI Stable Diffusion")
    out = tmp_media_dir / "ai_tagged.png"
    Image.fromarray(img).save(out, format="PNG", pnginfo=meta)
    return out


@pytest.fixture
def sample_audio_wav_path(tmp_media_dir: Path) -> Path:
    """Create a 2-second speech-like modulated 16kHz mono WAV file."""
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    # Formant-like speech bursts with natural amplitude modulation
    env = np.maximum(0.0, np.sin(2 * np.pi * 2.5 * t))
    sig = env * (
        0.35 * np.sin(2 * np.pi * 160 * t)
        + 0.22 * np.sin(2 * np.pi * 520 * t)
        + 0.12 * np.sin(2 * np.pi * 1450 * t)
    )
    rng = np.random.default_rng(7)
    sig += rng.normal(0, 0.008, size=t.shape)
    sig = np.clip(sig, -0.95, 0.95).astype(np.float32)
    out = tmp_media_dir / "sample_speech.wav"
    sf.write(str(out), sig, sr, subtype="PCM_16")
    return out


@pytest.fixture
def sample_silent_wav_path(tmp_media_dir: Path) -> Path:
    """Create a 1.5-second near-silent 16kHz mono WAV file."""
    sr = 16000
    sig = np.zeros(int(sr * 1.5), dtype=np.float32)
    out = tmp_media_dir / "silent.wav"
    sf.write(str(out), sig, sr, subtype="PCM_16")
    return out


@pytest.fixture
def sample_video_silent_path(tmp_media_dir: Path) -> Path:
    """Create a 1.5-second synthetic MP4 video without audio (30 frames)."""
    out = tmp_media_dir / "silent_clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, 20.0, (256, 256))
    for idx in range(30):
        frame = np.full((256, 256, 3), 90, dtype=np.uint8)
        cv2.ellipse(frame, (128, 128), (48, 62), 0, 0, 360, (140, 165, 195), -1)
        mouth_h = 4 + int(8 * abs(np.sin(idx * 0.4)))
        cv2.ellipse(frame, (128, 152), (16, mouth_h), 0, 0, 360, (70, 70, 145), -1)
        writer.write(frame)
    writer.release()
    return out

