"""Multilingual speech transcription and language detection (faster-whisper + Whisper fallback)."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from config import AUDIO_DIR, TARGET_AUDIO_SR, WHISPER_MODEL_SIZE
from core.router import MediaContext, extract_audio_16k_mono
from tools.base import MODEL_CACHE, clamp01, get_device, load_hf_local_first, make_tool_result

logger = logging.getLogger("deepproof.tools.asr")

SILENCE_RMS_THRESHOLD: float = 0.0008
SILENCE_PEAK_THRESHOLD: float = 0.005


def _load_audio_mono_16k(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Load WAV audio as float32 mono array resampled to 16 kHz."""
    data, sr = sf.read(str(audio_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_AUDIO_SR:
        g = math.gcd(int(sr), TARGET_AUDIO_SR)
        data = resample_poly(data, TARGET_AUDIO_SR // g, int(sr) // g).astype(np.float32)
        sr = TARGET_AUDIO_SR
    return data.astype(np.float32), sr


def _load_faster_whisper() -> Any:
    """Lazy-load faster-whisper WhisperModel (local cache first) with configurable model size."""
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    try:
        return WhisperModel(
            WHISPER_MODEL_SIZE, device=device, compute_type=compute_type, local_files_only=True
        )
    except Exception:
        return WhisperModel(
            WHISPER_MODEL_SIZE, device=device, compute_type=compute_type, local_files_only=False
        )


def _load_transformers_whisper() -> tuple[Any, Any, torch.device]:
    """Load HuggingFace Whisper model as fallback when ctranslate2 cannot execute."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_id = f"openai/whisper-{WHISPER_MODEL_SIZE}"
    device = get_device()
    processor = load_hf_local_first(AutoProcessor.from_pretrained, model_id)
    model = load_hf_local_first(AutoModelForSpeechSeq2Seq.from_pretrained, model_id)
    model.to(device)
    model.eval()
    return processor, model, device


def _transcribe_with_faster_whisper(audio_path: str) -> dict[str, Any]:
    """Run transcription and auto language detection via faster-whisper."""
    model = MODEL_CACHE.get_or_load(f"faster_whisper:{WHISPER_MODEL_SIZE}", _load_faster_whisper)
    segments_iter, info = model.transcribe(
        audio_path,
        beam_size=3,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    avg_logprobs: list[float] = []
    for seg in segments_iter:
        txt = (seg.text or "").strip()
        if txt:
            segments.append(
                {"start": round(float(seg.start), 2), "end": round(float(seg.end), 2), "text": txt}
            )
            texts.append(txt)
            lp = getattr(seg, "avg_logprob", None)
            if lp is not None:
                avg_logprobs.append(math.exp(max(-5.0, min(0.0, float(lp)))))

    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    token_conf = float(np.mean(avg_logprobs)) if avg_logprobs else lang_prob
    confidence = clamp01(0.55 * lang_prob + 0.45 * token_conf) if texts else 0.0

    return {
        "engine": f"faster-whisper-{WHISPER_MODEL_SIZE}",
        "language": getattr(info, "language", "unknown") or "unknown",
        "language_probability": lang_prob,
        "confidence": confidence,
        "text": " ".join(texts).strip(),
        "segments": segments,
    }


def _extract_result_token_probs(result_obj: Any) -> tuple[float | None, float | None]:
    """Compute (lang_prob, mean_token_prob) from a transformers generate result dict/ModelOutput."""
    if result_obj is None:
        return None, None
    scores = result_obj.get("scores") if isinstance(result_obj, dict) else getattr(result_obj, "scores", None)
    seqs = result_obj.get("sequences") if isinstance(result_obj, dict) else getattr(result_obj, "sequences", None)
    if not scores or seqs is None or len(scores) == 0:
        return None, None
    if seqs.ndim == 1:
        seqs = seqs.unsqueeze(0)
    start_offset = max(0, seqs.shape[1] - len(scores))
    step_probs: list[float] = []
    for idx, step_logits in enumerate(scores):
        if start_offset + idx >= seqs.shape[1]:
            break
        tok_id = int(seqs[0, start_offset + idx].item())
        logits_1d = step_logits[0] if step_logits.ndim > 1 else step_logits
        p = float(torch.softmax(logits_1d, dim=-1)[tok_id].item())
        step_probs.append(p)
    lang_p = step_probs[0] if step_probs else None
    mean_p = float(np.mean(step_probs)) if step_probs else None
    return lang_p, mean_p


def _transcribe_with_transformers(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Run chunked transcription (30s windows) via HuggingFace Whisper."""
    processor, model, device = MODEL_CACHE.get_or_load(
        f"transformers_whisper:{WHISPER_MODEL_SIZE}", _load_transformers_whisper
    )
    chunk_samples = 30 * sr
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    detected_lang = "unknown"
    lang_prob = 0.0
    token_probs: list[float] = []

    special_skip = {
        "startoftranscript",
        "endoftext",
        "transcribe",
        "translate",
        "notimestamps",
        "nospeech",
    }

    for offset in range(0, len(audio), chunk_samples):
        chunk = audio[offset : offset + chunk_samples]
        if len(chunk) < int(0.25 * sr):
            continue
        start_sec = offset / float(sr)
        chunk_dur = len(chunk) / float(sr)

        feats = processor(chunk, sampling_rate=sr, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            if offset == 0 and hasattr(model, "detect_language"):
                try:
                    lang_ids = model.detect_language(feats)
                    lang_tok = processor.tokenizer.decode(lang_ids[0])
                    m_lang = re.search(r"<\|([a-z]{2,3})\|>", lang_tok)
                    if m_lang and m_lang.group(1) not in special_skip:
                        detected_lang = m_lang.group(1)
                except Exception:
                    pass

            gen_out = model.generate(
                feats,
                max_new_tokens=224,
                task="transcribe",
                return_timestamps=True,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if isinstance(gen_out, dict):
            seq_tensor = gen_out.get("sequences")
            raw_segs = (gen_out.get("segments") or [[]])[0]
            if raw_segs:
                for seg in raw_segs:
                    s_t = round(start_sec + float(seg["start"]), 2)
                    e_t = round(start_sec + float(seg["end"]), 2)
                    seg_txt = processor.tokenizer.decode(
                        seg["tokens"], skip_special_tokens=True
                    ).strip()
                    if seg_txt:
                        segments.append({"start": s_t, "end": e_t, "text": seg_txt})
                        texts.append(seg_txt)
                    lp, mp = _extract_result_token_probs(seg.get("result"))
                    if lp is not None and lang_prob == 0.0:
                        lang_prob = lp
                    if mp is not None:
                        token_probs.append(mp)
            elif seq_tensor is not None:
                clean_text = processor.batch_decode(seq_tensor, skip_special_tokens=True)[0].strip()
                if clean_text:
                    segments.append(
                        {"start": round(start_sec, 2), "end": round(start_sec + chunk_dur, 2), "text": clean_text}
                    )
                    texts.append(clean_text)
        else:
            seq_tensor = getattr(gen_out, "sequences", gen_out)
            clean_text = processor.batch_decode(seq_tensor, skip_special_tokens=True)[0].strip()
            if clean_text:
                segments.append(
                    {"start": round(start_sec, 2), "end": round(start_sec + chunk_dur, 2), "text": clean_text}
                )
                texts.append(clean_text)
            _, mp = _extract_result_token_probs(gen_out)
            if mp is not None:
                token_probs.append(mp)

        # Secondary check for language token if detect_language was unavailable
        if detected_lang == "unknown" and seq_tensor is not None:
            raw_tokens = processor.batch_decode(seq_tensor, skip_special_tokens=False)[0]
            for tag in re.findall(r"<\|([a-z]{2,3})\|>", raw_tokens):
                if tag not in special_skip:
                    detected_lang = tag
                    break

    if not texts:
        return {
            "engine": f"transformers-whisper-{WHISPER_MODEL_SIZE}",
            "language": detected_lang,
            "language_probability": 0.0,
            "confidence": 0.0,
            "text": "",
            "segments": [],
        }

    mean_tok_prob = float(np.mean(token_probs)) if token_probs else 0.80
    eff_lang_prob = lang_prob if lang_prob > 0.05 else mean_tok_prob
    confidence = clamp01(0.50 * eff_lang_prob + 0.50 * mean_tok_prob)

    return {
        "engine": f"transformers-whisper-{WHISPER_MODEL_SIZE}",
        "language": detected_lang if detected_lang != "unknown" else "en",
        "language_probability": round(eff_lang_prob, 4),
        "confidence": round(confidence, 4),
        "text": " ".join(texts).strip(),
        "segments": segments,
    }


def extract_transcript_info(asr_result: dict[str, Any]) -> dict[str, Any]:
    """Parse transcript, language, and timestamped segments out of an ``asr`` tool result."""
    transcript = ""
    language = "unknown"
    segments: list[dict[str, str]] = []
    for line in asr_result.get("evidence", []):
        if line.startswith("Transcript:"):
            transcript = line[len("Transcript:") :].strip()
        elif line.startswith("Detected speech language:"):
            m = re.search(r"Detected speech language:\s*([a-zA-Z_-]+)", line)
            if m:
                language = m.group(1).lower()
        else:
            sm = re.match(r"^\[(\d+\.\d+s)\s*-\s*(\d+\.\d+s)\]\s*(.+)$", line)
            if sm:
                segments.append({"start": sm.group(1), "end": sm.group(2), "text": sm.group(3)})
    return {"transcript": transcript, "language": language, "segments": segments}


def run_asr(ctx: MediaContext) -> dict[str, Any]:
    """Transcribe speech and auto-detect language (EN/TA/HI) with timestamps and confidence."""
    audio_path_str = ctx.audio_path
    if (not ctx.has_audio or not audio_path_str) and ctx.media_type == "video":
        fallback_wav = AUDIO_DIR / f"{ctx.case_id}.wav"
        ok, _dur, _trunc, _warn = extract_audio_16k_mono(ctx.original_path, fallback_wav)
        if ok:
            audio_path_str = str(fallback_wav)

    if not audio_path_str:
        return make_tool_result(
            "asr",
            applicable=False,
            evidence=["No audio track available for speech transcription."],
        )

    audio_path = Path(audio_path_str)
    if not audio_path.exists():
        return make_tool_result(
            "asr",
            applicable=False,
            evidence=["Extracted audio file could not be found."],
            error=f"Missing audio file: {audio_path}",
        )

    audio, sr = _load_audio_mono_16k(audio_path)
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
        return make_tool_result(
            "asr",
            applicable=False,
            evidence=[
                f"Audio track is near-silent (RMS={rms:.5f}, peak={peak:.5f}); no speech detected."
            ],
        )

    # Normalize quiet microphones before ASR so low-gain speech is transcribed reliably
    norm_audio = (audio / peak * 0.90).astype(np.float32)

    asr_out: dict[str, Any]
    try:
        asr_out = _transcribe_with_faster_whisper(str(audio_path))
    except Exception as fw_exc:
        logger.info("faster-whisper unavailable (%s); falling back to transformers Whisper.", fw_exc)
        asr_out = _transcribe_with_transformers(norm_audio, sr)

    transcript = asr_out["text"]
    if not transcript:
        return make_tool_result(
            "asr",
            applicable=False,
            evidence=["Audio contains energy but no intelligible spoken words were transcribed."],
        )

    lang = asr_out["language"]
    lang_prob = float(asr_out["language_probability"])
    asr_conf = clamp01(float(asr_out.get("confidence", lang_prob)))

    evidence: list[str] = [
        f"ASR engine: {asr_out['engine']}",
        f"Detected speech language: {lang} (probability={lang_prob:.2f})",
        f"Transcript: {transcript}",
    ]
    for seg in asr_out["segments"][:10]:
        evidence.append(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")

    return make_tool_result(
        "asr",
        applicable=True,
        fake_score=0.0,
        confidence=asr_conf,
        evidence=evidence,
        regions=[],
        heatmap_path=None,
        ood_score=None,
        error=None,
    )
