"""Audio-visual lip-sync verification via mouth-opening vs speech-energy cross-correlation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import librosa
import numpy as np
import soundfile as sf
from PIL import Image

from config import HEATMAPS_DIR, TARGET_AUDIO_SR
from core.router import MediaContext
from tools.base import clamp01, make_tool_result
from tools.face_utils import detect_primary_face

logger = logging.getLogger("deepproof.tools.lipsync")

SILENCE_RMS_THRESHOLD: float = 0.004


def _bandpass_speech_energy(audio: np.ndarray, sr: int, timestamps: list[float], win_sec: float = 0.08) -> np.ndarray:
    """Compute RMS speech-band energy aligned to each video frame timestamp."""
    if len(audio) == 0:
        return np.zeros(len(timestamps), dtype=np.float32)

    # Bandpass emphasize 250Hz - 3500Hz human speech band using FFT mask
    n = len(audio)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(audio)
    speech_mask = (freqs >= 250.0) & (freqs <= 3500.0)
    spec_filtered = spec * speech_mask
    speech_sig = np.fft.irfft(spec_filtered, n=n).astype(np.float32)

    half_win = max(1, int(win_sec * sr))
    energies: list[float] = []
    for ts in timestamps:
        center = int(round(ts * sr))
        s = max(0, center - half_win)
        e = min(len(speech_sig), center + half_win)
        seg = speech_sig[s:e]
        energies.append(float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0)
    return np.asarray(energies, dtype=np.float32)


def _normalized_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation with zero-variance guard."""
    if len(a) < 3 or float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return 0.0
    a_z = (a - a.mean()) / (a.std() + 1e-8)
    b_z = (b - b.mean()) / (b.std() + 1e-8)
    return float(np.mean(a_z * b_z))


def run_lipsync_check(ctx: MediaContext) -> dict[str, Any]:
    """Verify synchronization between facial lip openings and speech audio envelope."""
    if ctx.media_type != "video":
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=["Lip-sync verification applies only to video files with both video and audio."],
        )

    if not ctx.has_audio or not ctx.audio_path or not Path(ctx.audio_path).exists():
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=["Audio track missing from video; lip-sync verification skipped."],
        )

    if len(ctx.frame_paths) < 4:
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=["Insufficient decoded video frames (< 4) for temporal lip-sync alignment."],
        )

    audio, sr = sf.read(ctx.audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_AUDIO_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_AUDIO_SR)
        sr = TARGET_AUDIO_SR

    overall_rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    if overall_rms < SILENCE_RMS_THRESHOLD:
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=[f"Audio track is silent (RMS={overall_rms:.5f}); lip-sync verification skipped."],
        )

    # Track mouth aspect ratio across sampled frames
    mars: list[float] = []
    valid_ts: list[float] = []
    mouth_boxes: list[list[int]] = []
    valid_frame_paths: list[str] = []

    timestamps = ctx.frame_timestamps or [
        i * (ctx.duration_sec or 1.0) / max(1, len(ctx.frame_paths) - 1)
        for i in range(len(ctx.frame_paths))
    ]

    for fpath, ts in zip(ctx.frame_paths, timestamps):
        with Image.open(fpath) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        obs = detect_primary_face(rgb)
        if obs is None:
            continue
        mars.append(obs.mouth_aspect_ratio)
        valid_ts.append(float(ts))
        mouth_boxes.append(obs.mouth_bbox)
        valid_frame_paths.append(fpath)

    if len(mars) < 4:
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=[
                f"Only {len(mars)} frame(s) contained a trackable face (need >= 4); lip-sync skipped."
            ],
        )

    mar_arr = np.asarray(mars, dtype=np.float32)
    mar_vel = np.abs(np.gradient(mar_arr))
    lip_signal = 0.65 * (mar_arr - mar_arr.min()) + 0.35 * mar_vel

    speech_env = _bandpass_speech_energy(audio, sr, valid_ts)
    if float(np.std(speech_env)) < 1e-5:
        return make_tool_result(
            "lipsync",
            applicable=False,
            evidence=["Audio energy envelope is flat/unmodulated; no dynamic speech bursts to align."],
        )

    # Cross-correlate across temporal lags (-2 to +2 sampled steps)
    zero_corr = _normalized_corr(lip_signal, speech_env)
    best_lag = 0
    best_corr = zero_corr
    for lag in (-2, -1, 1, 2):
        if abs(lag) >= len(lip_signal) - 2:
            continue
        if lag > 0:
            c = _normalized_corr(lip_signal[lag:], speech_env[:-lag])
        else:
            c = _normalized_corr(lip_signal[:lag], speech_env[-lag:])
        if c > best_corr:
            best_corr = c
            best_lag = lag

    dt_mean = float(np.mean(np.diff(valid_ts))) if len(valid_ts) > 1 else 0.1
    lag_ms = best_lag * dt_mean * 1000.0

    # Check loud-speech / static-closed-mouth mismatch rate
    loud_thr = float(np.percentile(speech_env, 65))
    mouth_open_thr = float(np.percentile(mar_arr, 35))
    loud_frames = speech_env >= loud_thr
    if np.any(loud_frames):
        closed_during_speech = float(np.mean((mar_arr <= mouth_open_thr) & loud_frames) / np.mean(loud_frames))
    else:
        closed_during_speech = 0.0

    # Low or negative zero-lag correlation or significant lag shift signals desync / dubbing / lip-sync deepfake
    corr_penalty = clamp01((0.35 - zero_corr) / 0.70)
    lag_penalty = clamp01(abs(lag_ms) / 350.0) if (best_corr - zero_corr) > 0.18 else 0.0
    mismatch_penalty = clamp01((closed_during_speech - 0.30) / 0.50)

    fake_score = clamp01(0.55 * corr_penalty + 0.25 * mismatch_penalty + 0.20 * lag_penalty)
    motion_dynamic = clamp01(float(np.std(mar_arr)) / 0.05)
    confidence = clamp01(0.35 + 0.35 * (len(mars) / 12.0) + 0.30 * motion_dynamic)

    # Render annotated mouth ROI overlay on the middle tracked frame
    mid_idx = len(valid_frame_paths) // 2
    with Image.open(valid_frame_paths[mid_idx]) as im:
        vis = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    mx1, my1, mx2, my2 = mouth_boxes[mid_idx]
    box_color = (230, 50, 50) if fake_score >= 0.58 else (30, 190, 90)
    cv2.rectangle(vis, (mx1, my1), (mx2, my2), box_color, 3)
    cv2.putText(
        vis,
        f"Sync r={zero_corr:.2f}",
        (max(4, mx1), max(18, my1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        box_color,
        2,
    )
    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    overlay_path = HEATMAPS_DIR / f"{ctx.case_id}_lipsync.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    evidence = [
        f"Tracked lip motion across {len(mars)}/{len(ctx.frame_paths)} video frames aligned with 250-3500Hz speech energy.",
        f"Zero-lag mouth-to-speech correlation: r={zero_corr:.2f}; peak lag-adjusted correlation: r={best_corr:.2f} (offset={lag_ms:+.0f}ms).",
        f"Loud-speech with minimal lip opening ratio: {closed_during_speech:.2f}.",
    ]
    if fake_score >= 0.60:
        evidence.append("Weak or shifted audio-visual lip correlation suggests possible dubbing or lip-sync manipulation.")
    elif fake_score <= 0.38:
        evidence.append("Lip aperture dynamics align closely with speech energy envelope.")

    return make_tool_result(
        "lipsync",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=[{"bbox": mouth_boxes[mid_idx], "score": round(fake_score, 4)}],
        heatmap_path=str(overlay_path),
        ood_score=None,
        error=None,
    )

