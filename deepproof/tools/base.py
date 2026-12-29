"""Shared tool result schema, validation, lazy model cache, and heatmap helpers."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from config import CACHE_DIR, HEATMAPS_DIR

logger = logging.getLogger("deepproof.tools.base")

REQUIRED_TOOL_KEYS: tuple[str, ...] = (
    "tool",
    "applicable",
    "fake_score",
    "confidence",
    "evidence",
    "regions",
    "heatmap_path",
    "ood_score",
    "error",
)


class ModelCache:
    """Thread-safe lazy singleton cache for heavy pretrained ML models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, Any] = {}

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        """Return cached object for ``key`` or invoke ``loader()`` once."""
        if key in self._store:
            return self._store[key]
        with self._lock:
            if key not in self._store:
                logger.info("Lazy-loading model resource: %s", key)
                self._store[key] = loader()
            return self._store[key]

    def has(self, key: str) -> bool:
        """Check whether ``key`` is already cached."""
        return key in self._store

    def clear(self) -> None:
        """Clear all cached models (primarily for testing)."""
        with self._lock:
            self._store.clear()


def load_hf_local_first(loader_fn: Callable[..., Any], model_id: str, **kwargs: Any) -> Any:
    """Try loading a HuggingFace model/processor from local cache first to avoid offline delays."""
    kwargs.setdefault("cache_dir", str(CACHE_DIR / "huggingface" / "hub"))
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_id, local_files_only=False, **kwargs)


MODEL_CACHE = ModelCache()


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clamp01(value: float | int | None, default: float = 0.0) -> float:
    """Clamp numeric value safely into ``[0.0, 1.0]`` as a Python float."""
    if value is None:
        return float(default)
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float(default)
    if np.isnan(val) or np.isinf(val):
        return float(default)
    return float(max(0.0, min(1.0, val)))


def normalize_regions(regions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Sanitize region dicts to ``[{"bbox": [x1, y1, x2, y2], "score": float}]``."""
    clean: list[dict[str, Any]] = []
    if not regions:
        return clean
    for reg in regions:
        if not isinstance(reg, dict):
            continue
        bbox = reg.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        clean.append({"bbox": [x1, y1, x2, y2], "score": round(clamp01(reg.get("score"), 0.5), 4)})
    return clean


def make_tool_result(
    tool: str,
    *,
    applicable: bool = True,
    fake_score: float = 0.0,
    confidence: float = 0.0,
    evidence: list[str] | None = None,
    regions: list[dict[str, Any]] | None = None,
    heatmap_path: str | Path | None = None,
    ood_score: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build and validate a strict tool-contract dictionary."""
    clean_ood: float | None = None
    if ood_score is not None:
        clean_ood = round(clamp01(ood_score, 0.0), 4)

    result: dict[str, Any] = {
        "tool": str(tool),
        "applicable": bool(applicable),
        "fake_score": round(clamp01(fake_score, 0.0), 4) if applicable else 0.0,
        "confidence": round(clamp01(confidence, 0.0), 4) if applicable else 0.0,
        "evidence": [str(item) for item in (evidence or []) if str(item).strip()],
        "regions": normalize_regions(regions) if applicable else [],
        "heatmap_path": str(heatmap_path) if (applicable and heatmap_path) else None,
        "ood_score": clean_ood,
        "error": str(error) if error else None,
    }
    validate_tool_result(result)
    return result


def validate_tool_result(result: dict[str, Any]) -> None:
    """Assert that ``result`` strictly satisfies the DeepProof tool contract."""
    if not isinstance(result, dict):
        raise TypeError(f"Tool result must be a dict, got {type(result).__name__}")
    missing = [k for k in REQUIRED_TOOL_KEYS if k not in result]
    if missing:
        raise ValueError(f"Tool result missing required keys: {missing}")
    if not isinstance(result["tool"], str) or not result["tool"]:
        raise ValueError("'tool' must be a non-empty string")
    if not isinstance(result["applicable"], bool):
        raise ValueError("'applicable' must be a bool")
    for score_key in ("fake_score", "confidence"):
        val = result[score_key]
        if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"'{score_key}' must be in [0.0, 1.0], got {val!r}")
    if not isinstance(result["evidence"], list) or not all(
        isinstance(x, str) for x in result["evidence"]
    ):
        raise ValueError("'evidence' must be a list[str]")
    if not isinstance(result["regions"], list):
        raise ValueError("'regions' must be a list")
    for r in result["regions"]:
        if (
            not isinstance(r, dict)
            or "bbox" not in r
            or "score" not in r
            or not isinstance(r["bbox"], list)
            or len(r["bbox"]) != 4
        ):
            raise ValueError(f"Invalid region entry: {r!r}")


def safe_tool_run(
    tool_name: str, fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any
) -> dict[str, Any]:
    """Execute ``fn`` safely so no forensic tool ever crashes the pipeline."""
    try:
        res = fn(*args, **kwargs)
        validate_tool_result(res)
        return res
    except Exception as exc:
        logger.exception("Tool '%s' failed with exception: %s", tool_name, exc)
        return make_tool_result(
            tool_name,
            applicable=False,
            fake_score=0.0,
            confidence=0.0,
            evidence=[f"Tool '{tool_name}' encountered an error and was skipped safely."],
            error=f"{type(exc).__name__}: {exc}",
        )


def heatmap_to_overlay_and_regions(
    image_rgb: np.ndarray,
    salience_map: np.ndarray,
    *,
    output_stem: str,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.45,
    threshold_quantile: float = 0.82,
    max_regions: int = 4,
    min_area_ratio: float = 0.015,
) -> tuple[str, list[dict[str, Any]]]:
    """Render an RGB overlay image from a normalized ``[0, 1]`` salience map and extract top bboxes.

    Args:
        image_rgb: Source image as uint8 RGB ``(H, W, 3)``.
        salience_map: 2D float array (any resolution, resized to match ``image_rgb``).
        output_stem: Filename stem for saving PNG under ``HEATMAPS_DIR``.
        colormap: OpenCV colormap flag.
        alpha: Blend ratio of heatmap color over original image.
        threshold_quantile: Quantile threshold above which connected regions are extracted.
        max_regions: Maximum number of top bounding boxes to return.
        min_area_ratio: Minimum fraction of image area for a region to be kept.

    Returns:
        Tuple of ``(saved_overlay_path, regions_list)``.
    """
    h, w = image_rgb.shape[:2]
    sal = np.asarray(salience_map, dtype=np.float32)
    if sal.ndim != 2:
        sal = np.mean(sal, axis=-1) if sal.ndim == 3 else sal.reshape(h, w)
    sal = np.nan_to_num(sal, nan=0.0, posinf=1.0, neginf=0.0)
    s_min, s_max = float(sal.min()), float(sal.max())
    if s_max - s_min > 1e-8:
        sal_norm = (sal - s_min) / (s_max - s_min)
    else:
        sal_norm = np.zeros_like(sal, dtype=np.float32)

    sal_resized = cv2.resize(sal_norm, (w, h), interpolation=cv2.INTER_CUBIC)
    sal_resized = np.clip(sal_resized, 0.0, 1.0)
    sal_u8 = (sal_resized * 255).astype(np.uint8)

    heat_bgr = cv2.applyColorMap(sal_u8, colormap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, heat_rgb, alpha, 0.0)

    # Extract suspicious bounding boxes via high-salience contours
    regions: list[dict[str, Any]] = []
    if float(sal_resized.max()) > 0.15:
        thr = max(0.45, float(np.quantile(sal_resized, threshold_quantile)))
        mask = (sal_resized >= thr).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(64.0, h * w * min_area_ratio)
        candidates: list[tuple[float, list[int]]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < min_area:
                continue
            patch_score = float(sal_resized[y : y + bh, x : x + bw].mean())
            candidates.append((patch_score, [int(x), int(y), int(x + bw), int(y + bh)]))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for score, bbox in candidates[:max_regions]:
            regions.append({"bbox": bbox, "score": round(clamp01(score), 4)})

    # Draw subtle dashed/clean borders on overlay for top regions
    for reg in regions:
        x1, y1, x2, y2 = reg["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)

    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HEATMAPS_DIR / f"{output_stem}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return str(out_path), regions

