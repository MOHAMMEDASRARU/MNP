"""Unit tests for tools/asr.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from config import SAMPLES_DIR
from core.router import route_media
from tools.asr import extract_transcript_info, run_asr
from tools.base import validate_tool_result


def _synthesize_spoken_wav(out_wav: Path, text: str) -> bool:
    """Try generating real English spoken WAV via Windows System.Speech when available."""
    if sys.platform != "win32":
        return False
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{str(out_wav)}'); "
        f"$s.Speak('{text}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000


def test_asr_skips_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    res = run_asr(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False


def test_asr_skips_silent_audio(sample_silent_wav_path: Path) -> None:
    ctx = route_media(sample_silent_wav_path)
    res = run_asr(ctx)
    validate_tool_result(res)
    assert res["applicable"] is False


def test_asr_transcribes_spoken_audio_with_timestamps_and_confidence(tmp_media_dir: Path) -> None:
    demo_en = SAMPLES_DIR / "real_en.wav"
    if not demo_en.exists():
        demo_en = tmp_media_dir / "spoken_en.wav"
        if not _synthesize_spoken_wav(demo_en, "The Reserve Bank of India announced a new security update today."):
            return
    ctx = route_media(demo_en)
    res = run_asr(ctx)
    validate_tool_result(res)
    assert res["applicable"] is True
    assert 0.0 < res["confidence"] <= 1.0
    info = extract_transcript_info(res)
    assert info["language"] in {"en", "english"}
    assert len(info["transcript"]) > 10
    assert len(info["segments"]) >= 1


def test_asr_detects_tamil_and_hindi_when_samples_present() -> None:
    for fname, expected_codes in [("real_ta.wav", {"ta", "tam"}), ("real_hi.wav", {"hi", "hin"})]:
        fpath = SAMPLES_DIR / fname
        if not fpath.exists():
            continue
        ctx = route_media(fpath)
        res = run_asr(ctx)
        validate_tool_result(res)
        assert res["applicable"] is True
        assert 0.0 < res["confidence"] <= 1.0
        info = extract_transcript_info(res)
        assert info["language"] in expected_codes
        assert len(info["transcript"]) > 5
