"""Configuration settings, thresholds, model IDs, and path constants for DeepProof-GenAI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Base project paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
SAMPLES_DIR: Path = BASE_DIR / "samples"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
HEATMAPS_DIR: Path = OUTPUTS_DIR / "heatmaps"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
FRAMES_DIR: Path = OUTPUTS_DIR / "frames"
AUDIO_DIR: Path = OUTPUTS_DIR / "audio"
FONTS_DIR: Path = BASE_DIR / "fonts"
MODELS_DIR: Path = DATA_DIR / "models"

# Load .env before reading env vars
load_dotenv(BASE_DIR / ".env", override=False)

_cache_override = os.getenv("DEEPPROOF_CACHE_DIR", "").strip()
CACHE_DIR: Path = Path(_cache_override) if _cache_override else (DATA_DIR / "cache")

# Ensure workspace directories exist
for _d in (
    DATA_DIR,
    SAMPLES_DIR,
    OUTPUTS_DIR,
    HEATMAPS_DIR,
    REPORTS_DIR,
    FRAMES_DIR,
    AUDIO_DIR,
    FONTS_DIR,
    MODELS_DIR,
    CACHE_DIR,
    CACHE_DIR / "huggingface",
    CACHE_DIR / "torch",
    CACHE_DIR / "keras",
    CACHE_DIR / "matplotlib",
):
    _d.mkdir(parents=True, exist_ok=True)

# Isolate model/framework caches cleanly inside workspace cache unless explicitly set by user
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("KERAS_HOME", str(CACHE_DIR / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def _ensure_soxr_compat() -> None:
    """Provide a SciPy polyphase fallback if native ``soxr_ext`` is blocked by OS policy."""
    import importlib.machinery
    import math
    import sys
    import types

    try:
        import soxr  # noqa: F401
    except (ImportError, OSError):
        import numpy as np
        from scipy.signal import resample_poly

        stub = types.ModuleType("soxr")

        def _scipy_resample(
            x: Any, in_rate: float, out_rate: float, quality: str = "HQ"
        ) -> Any:
            arr = np.asarray(x, dtype=np.float32)
            in_i = max(1, int(round(in_rate)))
            out_i = max(1, int(round(out_rate)))
            if in_i == out_i:
                return arr
            g = math.gcd(in_i, out_i)
            return resample_poly(arr, out_i // g, in_i // g, axis=0).astype(np.float32)

        stub.resample = _scipy_resample  # type: ignore[attr-defined]
        stub.__version__ = "0.0.0-scipy-fallback"  # type: ignore[attr-defined]
        stub.__spec__ = importlib.machinery.ModuleSpec("soxr", None)
        sys.modules["soxr"] = stub


_ensure_soxr_compat()

# Logging configuration
LOG_LEVEL: str = os.getenv("DEEPPROOF_LOG_LEVEL", "INFO").upper()


def configure_logging() -> logging.Logger:
    """Configure root logger for DeepProof-GenAI and return package logger."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("deepproof")


logger = configure_logging()

# API & Agent settings
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "").strip() or "claude-sonnet-4-20250514"
ANTHROPIC_MODEL_FAST: str = (
    os.getenv("ANTHROPIC_MODEL_FAST", "").strip() or "claude-haiku-4-5-20251001"
)
AGENT_MAX_TOOL_CALLS: int = 10
AGENT_TIMEOUT_SEC: float = 45.0
AGENT_MAX_RETRIES: int = 2

# Media processing limits
MAX_IMAGE_SIDE: int = 1024
THUMBNAIL_MAX_SIDE: int = 420
MIN_VIDEO_FRAMES: int = 8
DEFAULT_VIDEO_FRAMES: int = 12
MAX_VIDEO_FRAMES: int = 16
MAX_MEDIA_DURATION_SEC: float = 60.0
TARGET_AUDIO_SR: int = 16000

# Pretrained Model IDs (all public, non-gated)
IMAGE_CLASSIFIER_MODEL_ID: str = os.getenv(
    "DEEPPROOF_IMAGE_MODEL", "umm-maybe/AI-image-detector"
)
CLIP_MODEL_NAME: str = os.getenv("DEEPPROOF_CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED: str = os.getenv("DEEPPROOF_CLIP_PRETRAINED", "laion2b_s34b_b79k")
VAE_MODEL_ID: str = os.getenv("DEEPPROOF_VAE_MODEL", "stabilityai/sd-vae-ft-mse")
WHISPER_MODEL_OPTIONS: tuple[str, ...] = ("tiny", "base", "small", "medium", "large-v3")
WHISPER_MODEL_SIZE: str = os.getenv("DEEPPROOF_WHISPER_SIZE", "small")
VOICE_DETECTOR_MODEL_ID: str = os.getenv(
    "DEEPPROOF_VOICE_MODEL", "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
)
MEDIAPIPE_FACE_LANDMARKER_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MEDIAPIPE_FACE_LANDMARKER_PATH: Path = MODELS_DIR / "face_landmarker.task"

# Reference embeddings for OOD detection
REFERENCE_EMBEDDINGS_PATH: Path = DATA_DIR / "reference_embeddings.npz"
VOICE_REFERENCE_EMBEDDINGS_PATH: Path = DATA_DIR / "voice_reference_embeddings.npz"
VOICE_OOD_THRESHOLD: float = float(os.getenv("DEEPPROOF_VOICE_OOD_THRESHOLD", "0.38"))

# Forensic tool weights (used in fusion after calibration)
TOOL_WEIGHTS: dict[str, float] = {
    "image_detector": 1.35,
    "reconstruction": 1.00,
    "physics_checker": 0.90,
    "semantic_inspector": 0.25,
    "lipsync": 1.15,
    "voice_detector": 1.30,
    "metadata": 0.45,
    "factcheck": 0.40,
    "asr": 0.00,  # Informational transcription tool; never biases fake score directly
}

# Temperature scaling parameters (>1 softens overconfident logits, <1 sharpens)
DETECTOR_TEMPERATURES: dict[str, float] = {
    "image_detector": 1.35,
    "reconstruction": 1.15,
    "physics_checker": 1.10,
    "lipsync": 1.15,
    "voice_detector": 1.30,
    "metadata": 1.25,
    "factcheck": 1.20,
}

# Calibration, OOD, Self-verification & Disagreement thresholds
VERIFY_DROP_THRESHOLD: float = float(os.getenv("DEEPPROOF_VERIFY_THRESHOLD", "0.05"))
OOD_THRESHOLD: float = float(os.getenv("DEEPPROOF_OOD_THRESHOLD", "0.32"))
OOD_MAX_PENALTY: float = 0.35
OOD_WARNING_TEXT: str = (
    "Possibly made by an unfamiliar AI tool; treat this result with caution."
)

DISAGREEMENT_HIGH_FAKE: float = 0.68
DISAGREEMENT_LOW_FAKE: float = 0.32
DISAGREEMENT_MIN_CONF: float = 0.55

VERDICT_FAKE_THRESHOLD: float = 0.62
VERDICT_REAL_THRESHOLD: float = 0.38
MIN_DECISION_CONFIDENCE: float = 0.35

# Paths for history and user feedback
HISTORY_PATH: Path = OUTPUTS_DIR / "history.jsonl"
FEEDBACK_CSV_PATH: Path = OUTPUTS_DIR / "feedback.csv"

# Supported languages
SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
}

# Font paths and CDN download URLs for multilingual PDF rendering
FONT_FILES: dict[str, tuple[str, str]] = {
    "en": (
        "NotoSans-Regular.ttf",
        "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSans/hinted/ttf/NotoSans-Regular.ttf",
    ),
    "en-bold": (
        "NotoSans-Bold.ttf",
        "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSans/hinted/ttf/NotoSans-Bold.ttf",
    ),
    "ta": (
        "NotoSansTamil-Regular.ttf",
        "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSansTamil/hinted/ttf/NotoSansTamil-Regular.ttf",
    ),
    "hi": (
        "NotoSansDevanagari-Regular.ttf",
        "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Regular.ttf",
    ),
}

DISCLAIMER_BANNER: str = (
    "SCREENING TOOL NOTICE: DeepProof-GenAI is an automated AI-assisted forensic screening "
    "tool designed to guide human judgment. Its findings are probabilistic indicators, NOT final legal proof."
)

