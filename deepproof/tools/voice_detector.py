"""Wav2Vec2-based voice-clone / spoof detector with 4s windowing, OOD distance, and timeline plot."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import (
    HEATMAPS_DIR,
    TARGET_AUDIO_SR,
    VOICE_DETECTOR_MODEL_ID,
    VOICE_REFERENCE_EMBEDDINGS_PATH,
)
from core.router import MediaContext
from tools.base import MODEL_CACHE, clamp01, get_device, load_hf_local_first, make_tool_result

logger = logging.getLogger("deepproof.tools.voice_detector")

SILENCE_RMS_THRESHOLD: float = 0.0008
SILENCE_PEAK_THRESHOLD: float = 0.005
WINDOW_SECONDS: float = 4.0
SUSPICIOUS_WINDOW_THRESHOLD: float = 0.55


def _load_voice_model() -> tuple[Any, Any, torch.device, int, int]:
    """Lazy-load pretrained Wav2Vec2 deepfake audio classifier."""
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    device = get_device()
    extractor = load_hf_local_first(AutoFeatureExtractor.from_pretrained, VOICE_DETECTOR_MODEL_ID)
    model = load_hf_local_first(
        AutoModelForAudioClassification.from_pretrained, VOICE_DETECTOR_MODEL_ID
    )
    model.to(device)
    model.eval()

    id2label = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
    fake_idx = 0
    real_idx = 1
    for idx, name in id2label.items():
        if any(tok in name for tok in ("fake", "spoof", "synthetic", "clone", "ai")):
            fake_idx = idx
        elif any(tok in name for tok in ("real", "bonafide", "human", "genuine")):
            real_idx = idx
    if fake_idx == real_idx and len(id2label) >= 2:
        real_idx = 1 - fake_idx

    return extractor, model, device, fake_idx, real_idx


def _preprocess_audio(audio_path: Path) -> tuple[np.ndarray, int, float, float]:
    """Load mono audio, resample to 16 kHz, trim leading/trailing silence, and normalize."""
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_AUDIO_SR:
        g = math.gcd(int(sr), TARGET_AUDIO_SR)
        audio = resample_poly(audio, TARGET_AUDIO_SR // g, int(sr) // g).astype(np.float32)
        sr = TARGET_AUDIO_SR

    raw_rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    raw_peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if raw_rms < SILENCE_RMS_THRESHOLD or raw_peak < SILENCE_PEAK_THRESHOLD or len(audio) < int(0.4 * sr):
        return np.zeros(0, dtype=np.float32), sr, 0.0, raw_rms

    # Trim leading/trailing silence
    trimmed, trim_idx = librosa.effects.trim(audio, top_db=28)
    trim_offset_sec = float(trim_idx[0]) / float(sr)
    if len(trimmed) < int(0.4 * sr):
        return np.zeros(0, dtype=np.float32), sr, trim_offset_sec, 0.0

    # Remove DC offset and peak-normalize cleanly
    trimmed = trimmed - float(np.mean(trimmed))
    peak = float(np.max(np.abs(trimmed)))
    if peak > 1e-6:
        trimmed = (trimmed / peak) * 0.95
    norm_rms = float(np.sqrt(np.mean(trimmed**2)))
    return trimmed.astype(np.float32), sr, trim_offset_sec, norm_rms


def _compute_vocoder_forensics(audio: np.ndarray, sr: int) -> tuple[float, list[str]]:
    """Compute acoustic heuristics sensitive to neural vocoders (HF cutoff & spectral flatness)."""
    stft = np.abs(librosa.stft(audio, n_fft=1024, hop_length=256)) + 1e-9
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hf_mask = freqs >= 6200.0
    lf_mask = (freqs >= 200.0) & (freqs < 4000.0)
    hf_ratio = float(stft[hf_mask].mean() / (stft[lf_mask].mean() + 1e-9)) if np.any(hf_mask) else 0.0

    flatness = librosa.feature.spectral_flatness(S=stft**2)[0]
    mean_flatness = float(np.mean(flatness))

    hf_cutoff_signal = clamp01((0.025 - hf_ratio) / 0.024)
    flatness_signal = clamp01((0.015 - mean_flatness) / 0.014) if mean_flatness < 0.015 else 0.0
    acoustic_score = clamp01(0.65 * hf_cutoff_signal + 0.35 * flatness_signal)

    notes = [
        f"Acoustic high-frequency (>6.2kHz) to speech-band energy ratio: {hf_ratio:.4f}.",
        f"Mean spectral flatness: {mean_flatness:.4f}; vocoder anomaly signal: {acoustic_score:.2f}.",
    ]
    return acoustic_score, notes


def _generate_seed_voice_waves(sr: int = TARGET_AUDIO_SR) -> list[np.ndarray]:
    """Generate diverse speech-band reference waveforms for baseline Wav2Vec2 OOD calibration."""
    waves: list[np.ndarray] = []
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(17)
    for f0 in (110.0, 145.0, 185.0, 225.0, 265.0):
        env = np.maximum(0.05, np.sin(2.0 * np.pi * 2.5 * t) ** 2).astype(np.float32)
        sig = env * (
            0.40 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (f0 * 3.1) * t)
            + 0.15 * np.sin(2.0 * np.pi * (f0 * 6.2) * t)
        )
        sig += rng.normal(0.0, 0.01, size=len(t)).astype(np.float32)
        peak = float(np.max(np.abs(sig))) + 1e-8
        waves.append((sig / peak * 0.90).astype(np.float32))
    return waves


def _extract_embedding(out: Any) -> np.ndarray:
    """Extract L2-normalized intermediate acoustic embedding (Layer 6) for OOD distance."""
    hidden = out.hidden_states
    layer_idx = min(6, len(hidden) - 1)
    emb = hidden[layer_idx].mean(dim=1)
    emb = F.normalize(emb, dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
    return emb


def ensure_voice_reference_embeddings(
    extractor: Any, model: Any, device: torch.device
) -> np.ndarray:
    """Load or build stored Wav2Vec2 reference embedding matrix for audio OOD scoring."""
    if VOICE_REFERENCE_EMBEDDINGS_PATH.exists():
        data = np.load(VOICE_REFERENCE_EMBEDDINGS_PATH)
        if "embeddings" in data and data["embeddings"].shape[0] > 0:
            # Verify embedding dimension matches active model hidden size
            expected_dim = int(getattr(model.config, "hidden_size", data["embeddings"].shape[1]))
            if data["embeddings"].shape[1] == expected_dim:
                return data["embeddings"].astype(np.float32)

    from config import SAMPLES_DIR

    ref_waves: list[np.ndarray] = []
    for fname in ("real_en.wav", "real_ta.wav", "real_hi.wav"):
        fpath = SAMPLES_DIR / fname
        if fpath.exists():
            w, _, _, rms = _preprocess_audio(fpath)
            if len(w) >= int(0.5 * TARGET_AUDIO_SR) and rms >= SILENCE_RMS_THRESHOLD:
                ref_waves.append(w[: int(WINDOW_SECONDS * TARGET_AUDIO_SR)])

    if not ref_waves:
        ref_waves = _generate_seed_voice_waves()

    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for w in ref_waves:
            inputs = extractor(w, sampling_rate=TARGET_AUDIO_SR, return_tensors="pt", padding=True)
            out = model(input_values=inputs["input_values"].to(device), output_hidden_states=True)
            vecs.append(_extract_embedding(out))

    mat = np.stack(vecs, axis=0)
    VOICE_REFERENCE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(VOICE_REFERENCE_EMBEDDINGS_PATH, embeddings=mat)
    return mat


def _split_4s_windows(
    audio: np.ndarray, sr: int, trim_offset_sec: float
) -> list[tuple[float, float, np.ndarray]]:
    """Split preprocessed audio into sequential 4-second windows with absolute timestamps."""
    win_samples = int(WINDOW_SECONDS * sr)
    windows: list[tuple[float, float, np.ndarray]] = []
    n = len(audio)
    if n <= win_samples:
        windows.append(
            (round(trim_offset_sec, 2), round(trim_offset_sec + n / float(sr), 2), audio)
        )
        return windows

    pos = 0
    while pos < n:
        end = min(n, pos + win_samples)
        seg = audio[pos:end]
        # Ignore tiny trailing sliver (<0.5s) unless it is the only segment
        if len(seg) < int(0.5 * sr) and windows:
            break
        t0 = round(trim_offset_sec + pos / float(sr), 2)
        t1 = round(trim_offset_sec + end / float(sr), 2)
        windows.append((t0, t1, seg))
        if end == n:
            break
        pos += win_samples
    return windows


def _save_waveform_timeline_plot(
    audio: np.ndarray,
    sr: int,
    trim_offset_sec: float,
    timeline: list[dict[str, Any]],
    overall_score: float,
    ood_score: float,
    out_path: Path,
) -> str:
    """Save 2-panel waveform + per-window voice-clone score timeline plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_wave, ax_score) = plt.subplots(
        2, 1, figsize=(8.6, 4.4), gridspec_kw={"height_ratios": [1.1, 1.0]}, sharex=True
    )
    try:
        times = trim_offset_sec + np.arange(len(audio), dtype=np.float32) / float(sr)
        # Downsample waveform visually if very long so plotting stays instant
        stride = max(1, len(audio) // 4000)
        ax_wave.plot(times[::stride], audio[::stride], color="#334155", linewidth=0.7)
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_title(
            f"Voice Spoof Timeline (Overall Fake={overall_score:.2f} | OOD={ood_score:.2f})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_wave.grid(True, alpha=0.25)

        for entry in timeline:
            if entry["score"] >= SUSPICIOUS_WINDOW_THRESHOLD:
                ax_wave.axvspan(entry["start_sec"], entry["end_sec"], color="#ef4444", alpha=0.20)

        starts = [e["start_sec"] for e in timeline]
        widths = [max(0.25, e["end_sec"] - e["start_sec"]) for e in timeline]
        scores = [e["score"] for e in timeline]
        bar_colors = [
            "#ef4444" if s >= SUSPICIOUS_WINDOW_THRESHOLD else "#10b981" for s in scores
        ]
        ax_score.bar(starts, scores, width=widths, align="edge", color=bar_colors, edgecolor="#1e293b", alpha=0.85)
        ax_score.axhline(SUSPICIOUS_WINDOW_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.0, label="Suspicious (0.55)")
        ax_score.set_ylim(0.0, 1.05)
        ax_score.set_ylabel("Spoof Score")
        ax_score.set_xlabel("Time (seconds)")
        ax_score.grid(True, alpha=0.25)
        ax_score.legend(loc="upper right", fontsize=8)

        fig.tight_layout()
        fig.savefig(str(out_path), dpi=130)
        return str(out_path)
    finally:
        plt.close(fig)


def extract_voice_timeline(voice_result: dict[str, Any]) -> dict[str, Any]:
    """Parse per-window timeline and suspicious time ranges from ``voice_detector`` result."""
    timeline: list[dict[str, Any]] = []
    for line in voice_result.get("evidence", []):
        if line.startswith("Window timeline:"):
            for m in re.finditer(r"(\d+\.\d+)s-(\d+\.\d+)s:\s*(\d+\.\d+)", line):
                timeline.append(
                    {
                        "start_sec": float(m.group(1)),
                        "end_sec": float(m.group(2)),
                        "score": float(m.group(3)),
                    }
                )
    suspicious_ranges = [
        {
            "start_sec": round(r["bbox"][0] / 1000.0, 2),
            "end_sec": round(r["bbox"][2] / 1000.0, 2),
            "score": float(r["score"]),
        }
        for r in voice_result.get("regions", [])
        if len(r.get("bbox", [])) == 4
    ]
    return {"timeline": timeline, "suspicious_ranges": suspicious_ranges}


def run_voice_detector(ctx: MediaContext) -> dict[str, Any]:
    """Detect synthetic / cloned speech across 4-second windows with OOD check and timeline plot."""
    if not ctx.has_audio or not ctx.audio_path:
        return make_tool_result(
            "voice_detector",
            applicable=False,
            evidence=["No audio track available for voice spoof detection."],
        )

    audio_path = Path(ctx.audio_path)
    if not audio_path.exists():
        return make_tool_result(
            "voice_detector",
            applicable=False,
            evidence=["Audio WAV file missing on disk."],
            error=f"Missing file: {audio_path}",
        )

    audio, sr, trim_offset_sec, rms = _preprocess_audio(audio_path)
    if len(audio) == 0 or rms < SILENCE_RMS_THRESHOLD:
        return make_tool_result(
            "voice_detector",
            applicable=False,
            evidence=[
                f"Audio is silent or too short after silence trimming (RMS={rms:.5f}); voice detection skipped."
            ],
        )

    extractor, model, device, fake_idx, _real_idx = MODEL_CACHE.get_or_load(
        "voice_detector", _load_voice_model
    )
    ref_embs = ensure_voice_reference_embeddings(extractor, model, device)

    windows = _split_4s_windows(audio, sr, trim_offset_sec)
    timeline: list[dict[str, Any]] = []
    window_embs: list[np.ndarray] = []

    with torch.no_grad():
        for t0, t1, seg in windows:
            inputs = extractor(seg, sampling_rate=sr, return_tensors="pt", padding=True)
            input_values = inputs["input_values"].to(device)
            out = model(input_values=input_values, output_hidden_states=True)
            probs = torch.softmax(out.logits, dim=-1)
            w2v_p = float(probs[0, fake_idx].item())

            ac_p, _ = _compute_vocoder_forensics(seg, sr)
            win_score = clamp01(0.82 * w2v_p + 0.18 * ac_p)
            timeline.append({"start_sec": t0, "end_sec": t1, "score": round(win_score, 4)})
            window_embs.append(_extract_embedding(out))

    scores = [e["score"] for e in timeline]
    mean_score = float(np.mean(scores))
    peak_score = float(np.max(scores))
    fake_score = clamp01(0.70 * mean_score + 0.30 * peak_score)

    # Compute OOD score from cosine distance to stored Wav2Vec2 reference embeddings
    mean_emb = np.mean(np.stack(window_embs, axis=0), axis=0)
    mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-8)
    max_sim = float(np.max(ref_embs @ mean_emb))
    ood_score = clamp01(1.0 - max_sim)

    # Encode suspicious time ranges as millisecond intervals [start_ms, 0, end_ms, 1] inside tool contract regions
    regions: list[dict[str, Any]] = []
    for entry in timeline:
        if entry["score"] >= SUSPICIOUS_WINDOW_THRESHOLD:
            s_ms = int(round(entry["start_sec"] * 1000.0))
            e_ms = max(s_ms + 1, int(round(entry["end_sec"] * 1000.0)))
            regions.append({"bbox": [s_ms, 0, e_ms, 1], "score": entry["score"]})

    _, acoustic_notes = _compute_vocoder_forensics(audio, sr)
    decisiveness = abs(fake_score - 0.5) * 2.0
    chunk_consistency = 1.0 - min(1.0, float(np.std(scores)) * 2.0)
    confidence = clamp01(0.46 + 0.36 * decisiveness + 0.18 * chunk_consistency)

    plot_path = _save_waveform_timeline_plot(
        audio,
        sr,
        trim_offset_sec,
        timeline,
        fake_score,
        ood_score,
        HEATMAPS_DIR / f"{ctx.case_id}_voice_timeline.png",
    )

    timeline_str = ", ".join(
        f"{e['start_sec']:.1f}s-{e['end_sec']:.1f}s: {e['score']:.2f}" for e in timeline
    )
    evidence = [
        f"Wav2Vec2 spoof detector ({VOICE_DETECTOR_MODEL_ID}) across {len(timeline)} window(s): "
        f"mean={mean_score:.2f}, peak={peak_score:.2f}, OOD={ood_score:.3f}.",
        f"Window timeline: {timeline_str}",
    ] + acoustic_notes
    if regions:
        rng_txt = ", ".join(
            f"{r['bbox'][0]/1000.0:.1f}s-{r['bbox'][2]/1000.0:.1f}s (score={r['score']:.2f})"
            for r in regions
        )
        evidence.append(f"Suspicious time range(s): {rng_txt}")
    if fake_score >= 0.62:
        evidence.append("Acoustic and Wav2Vec2 embeddings match synthetic voice-clone / TTS patterns.")
    elif fake_score <= 0.38:
        evidence.append("Speech acoustics and Wav2Vec2 features are consistent with natural human vocalization.")

    return make_tool_result(
        "voice_detector",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=regions,
        heatmap_path=plot_path,
        ood_score=ood_score,
        error=None,
    )
