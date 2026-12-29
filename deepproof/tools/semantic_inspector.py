"""Anthropic Vision semantic anomaly inspector (weak, subjective cue with 1-call/case cap)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import config
from core.router import MediaContext
from tools.base import clamp01, make_tool_result

logger = logging.getLogger("deepproof.tools.semantic_inspector")

MAX_VISION_SIDE: int = 1024
MAX_VIDEO_INSPECT_FRAMES: int = 3
MAX_VISION_CONFIDENCE: float = 0.50

SEMANTIC_PROMPT: str = (
    "Inspect the provided image(s) ONLY for directly observable physical, anatomical, or scene anomalies "
    "in these specific categories: text/signage, hands/fingers, shadows/lighting direction, reflections, "
    "accessories (glasses/jewellery symmetry), background geometry, skin/hair texture.\n"
    "Report only what is visibly present. If nothing is wrong, return an empty list. "
    "Do not guess whether the image is AI-generated.\n\n"
    "Return ONLY strict valid JSON with this exact structure (no extra prose):\n"
    "{\n"
    '  "anomalies": [\n'
    '    {"category": "<one of the 7 categories>", "description": "<short visual observation>", '
    '"severity": <float 0.0-1.0>, "bbox": [<x1>, <y1>, <x2>, <y2>] or null}\n'
    "  ],\n"
    '  "anomaly_level": <float 0.0-1.0>\n'
    "}\n"
    "Coordinates in bbox must be normalised to [0.0, 1.0] as [x1, y1, x2, y2], or null."
)

_CALL_LOCK = threading.Lock()
_CALLS_BY_CASE: dict[str, int] = {}


def _frame_suspicion_score(frame_path: str) -> float:
    """Rank sampled video frames heuristically by high-frequency Laplacian artifact energy."""
    try:
        with Image.open(frame_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32)
        small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        lap = cv2.Laplacian(small, cv2.CV_32F)
        # Frames with either unusual high-frequency texture variance or abrupt edge spikes rank higher
        return float(np.std(lap) + 0.1 * np.max(np.abs(lap)))
    except Exception:
        return 0.0


def _select_target_frames(ctx: MediaContext) -> list[str]:
    """Select target image or top-3 suspicious sampled frames for a video."""
    if ctx.media_type == "image":
        cand = ctx.analysis_image_path or ctx.original_path
        return [cand] if cand and Path(cand).exists() else []

    existing = [p for p in (ctx.frame_paths or []) if p and Path(p).exists()]
    if not existing:
        return []
    if len(existing) <= MAX_VIDEO_INSPECT_FRAMES:
        return existing

    scored = [(idx, _frame_suspicion_score(p), p) for idx, p in enumerate(existing)]
    top = sorted(scored, key=lambda item: item[1], reverse=True)[:MAX_VIDEO_INSPECT_FRAMES]
    # Keep chronological order for coherent multi-frame context
    top_chrono = sorted(top, key=lambda item: item[0])
    return [item[2] for item in top_chrono]


def _encode_resized_jpeg_b64(image_path: str) -> tuple[str, int, int]:
    """Load RGB image, downsize longest side to <= 1024px, and return (base64_jpeg, orig_w, orig_h)."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        longest = max(orig_w, orig_h)
        if longest > MAX_VISION_SIDE:
            scale = MAX_VISION_SIDE / float(longest)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    return b64, orig_w, orig_h


def _parse_semantic_json(raw_text: str) -> tuple[list[dict[str, Any]], float]:
    """Extract and validate strict JSON anomalies list + overall anomaly_level."""
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in semantic inspector response.")

    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Semantic inspector JSON must be an object.")
    if "anomaly_level" not in data or "anomalies" not in data:
        raise ValueError("Missing required keys 'anomalies' or 'anomaly_level'.")
    if not isinstance(data["anomalies"], list):
        raise ValueError("'anomalies' must be a list.")

    anomaly_level = clamp01(float(data["anomaly_level"]))
    cleaned: list[dict[str, Any]] = []
    for item in data["anomalies"]:
        if not isinstance(item, dict):
            raise ValueError("Each anomaly entry must be a JSON object.")
        cat = str(item.get("category", "")).strip()
        desc = str(item.get("description", "")).strip()
        sev = clamp01(float(item.get("severity", anomaly_level)))
        raw_bbox = item.get("bbox")
        norm_bbox: list[float] | None = None
        if raw_bbox is not None:
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                raise ValueError(f"Invalid normalized bbox: {raw_bbox!r}")
            coords = [clamp01(float(v)) for v in raw_bbox]
            if coords[2] > coords[0] and coords[3] > coords[1]:
                norm_bbox = coords
        cleaned.append(
            {
                "category": cat or "unspecified",
                "description": desc,
                "severity": sev,
                "bbox": norm_bbox,
            }
        )
    return cleaned, anomaly_level


def _norm_bbox_to_pixels(norm_bbox: list[float], width: int, height: int) -> list[int] | None:
    """Convert normalized [x1, y1, x2, y2] in [0, 1] to integer pixel coordinates."""
    x1 = max(0, min(width - 1, int(round(norm_bbox[0] * width))))
    y1 = max(0, min(height - 1, int(round(norm_bbox[1] * height))))
    x2 = max(x1 + 1, min(width, int(round(norm_bbox[2] * width))))
    y2 = max(y1 + 1, min(height, int(round(norm_bbox[3] * height))))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def run_semantic_inspector(ctx: MediaContext) -> dict[str, Any]:
    """Run Anthropic Vision semantic anomaly check (capped at 1 call/case, low confidence <=0.5)."""
    if ctx.media_type == "audio":
        return make_tool_result(
            "semantic_inspector",
            applicable=False,
            evidence=["Semantic visual inspection does not apply to audio-only media."],
        )

    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return make_tool_result(
            "semantic_inspector",
            applicable=False,
            evidence=["ANTHROPIC_API_KEY is missing; vision semantic inspection skipped."],
        )

    frame_paths = _select_target_frames(ctx)
    if not frame_paths:
        return make_tool_result(
            "semantic_inspector",
            applicable=False,
            evidence=["No image or sampled video frames available for semantic inspection."],
        )

    case_key = ctx.case_id or str(ctx.original_path)
    with _CALL_LOCK:
        used = _CALLS_BY_CASE.get(case_key, 0)
        if used >= 1:
            return make_tool_result(
                "semantic_inspector",
                applicable=False,
                evidence=[f"Semantic vision call hard-capped at 1 per case (already invoked for {case_key})."],
            )
        _CALLS_BY_CASE[case_key] = used + 1

    content_blocks: list[dict[str, Any]] = []
    primary_w, primary_h = 0, 0
    for idx, fpath in enumerate(frame_paths):
        b64_img, orig_w, orig_h = _encode_resized_jpeg_b64(fpath)
        if idx == 0:
            primary_w, primary_h = orig_w, orig_h
        content_blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64_img,
                },
            }
        )
    content_blocks.append({"type": "text", "text": SEMANTIC_PROMPT})

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=config.AGENT_TIMEOUT_SEC)
        response = client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=900,
            temperature=0.0,
            messages=[{"role": "user", "content": content_blocks}],
        )
        usage = getattr(response, "usage", None)
        in_tok = getattr(usage, "input_tokens", None) if usage is not None else None
        out_tok = getattr(usage, "output_tokens", None) if usage is not None else None
        logger.info(
            "Semantic inspector usage case=%s frames=%d input_tokens=%s output_tokens=%s",
            case_key,
            len(frame_paths),
            in_tok,
            out_tok,
        )
        raw_text = "\n".join(
            blk.text for blk in getattr(response, "content", []) if getattr(blk, "type", "") == "text"
        )
        anomalies, anomaly_level = _parse_semantic_json(raw_text)
    except Exception as exc:
        logger.warning("Semantic inspector failed for %s: %s", case_key, exc)
        return make_tool_result(
            "semantic_inspector",
            applicable=False,
            evidence=[f"Semantic inspection skipped due to API/JSON parsing failure: {exc}"],
            error=f"{type(exc).__name__}: {exc}",
        )

    fake_score = clamp01(anomaly_level)
    confidence = min(MAX_VISION_CONFIDENCE, round(0.25 + 0.25 * anomaly_level, 4))

    regions: list[dict[str, Any]] = []
    evidence: list[str] = [
        f"Semantic vision inspection across {len(frame_paths)} frame(s): "
        f"anomaly_level={anomaly_level:.2f}, confidence={confidence:.2f} (weak subjective cue)."
    ]
    if not anomalies:
        evidence.append("No visible anomalies reported across checked visual categories.")
    else:
        for item in anomalies:
            evidence.append(
                f"[{item['category']}] {item['description']} (severity={item['severity']:.2f})"
            )
            if item["bbox"] is not None and primary_w > 0 and primary_h > 0:
                px_bbox = _norm_bbox_to_pixels(item["bbox"], primary_w, primary_h)
                if px_bbox is not None:
                    regions.append({"bbox": px_bbox, "score": item["severity"]})

    return make_tool_result(
        "semantic_inspector",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=regions,
        heatmap_path=None,
        ood_score=None,
        error=None,
    )

