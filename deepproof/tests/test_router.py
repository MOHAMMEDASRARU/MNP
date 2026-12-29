"""Unit tests for core/router.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import soundfile as sf

from core.router import detect_media_type, get_ffmpeg_executable, route_media


def test_detect_and_route_image(sample_image_path: Path) -> None:
    media_type, mime = detect_media_type(sample_image_path)
    assert media_type == "image"
    assert "image" in mime

    ctx = route_media(sample_image_path)
    assert ctx.media_type == "image"
    assert len(ctx.sha256) == 64
    assert ctx.analysis_image_path and Path(ctx.analysis_image_path).exists()
    assert ctx.thumbnail_path and Path(ctx.thumbnail_path).exists()
    assert ctx.width == 256 and ctx.height == 256
    assert ctx.has_audio is False


def test_route_audio_formats(sample_audio_wav_path: Path, tmp_media_dir: Path) -> None:
    ffmpeg = get_ffmpeg_executable()
    assert ffmpeg, "ffmpeg binary required for multi-format audio routing test"

    formats = [("wav", []), ("mp3", ["-c:a", "libmp3lame"]), ("ogg", ["-c:a", "libvorbis"]), ("m4a", ["-c:a", "aac"])]
    for ext, codec_args in formats:
        if ext == "wav":
            target = sample_audio_wav_path
        else:
            target = tmp_media_dir / f"test_audio.{ext}"
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(sample_audio_wav_path), *codec_args, str(target)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert proc.returncode == 0, f"ffmpeg failed for {ext}: {proc.stderr}"

        media_type, _ = detect_media_type(target)
        assert media_type == "audio", f"Expected audio for .{ext}, got {media_type}"
        ctx = route_media(target)
        assert ctx.media_type == "audio"
        assert ctx.has_audio is True
        assert ctx.audio_path and Path(ctx.audio_path).exists()
        info = sf.info(ctx.audio_path)
        assert info.samplerate == 16000
        assert info.channels == 1


def test_route_video_samples_8_to_16_frames(sample_video_silent_path: Path) -> None:
    ctx = route_media(sample_video_silent_path, num_frames=10)
    assert ctx.media_type == "video"
    assert 8 <= len(ctx.frame_paths) <= 16
    assert len(ctx.frame_paths) == 10
    assert len(ctx.frame_timestamps) == 10
    assert all(Path(p).exists() for p in ctx.frame_paths)
    assert ctx.has_audio is False
    assert ctx.thumbnail_path and Path(ctx.thumbnail_path).exists()
