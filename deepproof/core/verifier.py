"""Self-verification loop: mask suspicious regions and re-run detectors to drop false clues."""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from config import VERIFY_DROP_THRESHOLD
from core.router import MediaContext

logger = logging.getLogger("deepproof.core.verifier")


def mask_region_on_image(image_rgb: np.ndarray, bbox: list[int]) -> np.ndarray:
    """Hide a suspicious bounding box using Telea inpainting (or Gaussian blur for very large regions)."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))

    area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, h * w))
    out = image_rgb.copy()

    if area_ratio <= 0.35:
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 255
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    else:
        roi = out[y1:y2, x1:x2]
        k = max(15, ((min(x2 - x1, y2 - y1) // 3) | 1))
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        mean_col = np.mean(roi, axis=(0, 1), keepdims=True)
        out[y1:y2, x1:x2] = np.clip(0.65 * blurred + 0.35 * mean_col, 0, 255).astype(np.uint8)
    return out


def _default_detector_runners() -> dict[str, Callable[[np.ndarray], dict[str, Any]]]:
    """Return mapping of visual detector tool names to array-level re-inference callables."""
    from tools.image_detector import analyze_image_array
    from tools.physics_checker import analyze_image_physics
    from tools.reconstruction import analyze_image_reconstruction

    return {
        "image_detector": lambda arr: analyze_image_array(arr, save_heatmap=False),
        "reconstruction": lambda arr: analyze_image_reconstruction(arr, save_heatmap=False),
        "physics_checker": lambda arr: analyze_image_physics(arr, save_heatmap=False),
    }


def _select_target_image(ctx: MediaContext) -> np.ndarray | None:
    """Load the representative image/keyframe used for visual verification."""
    target_path = ctx.analysis_image_path or (ctx.frame_paths[0] if ctx.frame_paths else None)
    if not target_path:
        return None
    with Image.open(target_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def verify_suspicious_regions(
    ctx: MediaContext,
    tool_results: dict[str, dict[str, Any]],
    *,
    drop_threshold: float = VERIFY_DROP_THRESHOLD,
    detector_runners: dict[str, Callable[[np.ndarray], dict[str, Any]]] | None = None,
    target_image_rgb: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Verify every flagged visual region by masking it and re-running the originating detector.

    Returns:
        ``(updated_tool_results, verification_summary)``
    """
    updated = copy.deepcopy(tool_results)
    rgb = target_image_rgb if target_image_rgb is not None else _select_target_image(ctx)

    summary: dict[str, Any] = {
        "clues_checked": 0,
        "clues_confirmed": 0,
        "clues_discarded": 0,
        "threshold": float(drop_threshold),
        "summary_line": "Clues checked: 0, confirmed: 0, discarded: 0",
        "details": [],
    }

    if rgb is None:
        return updated, summary

    runners = detector_runners if detector_runners is not None else _default_detector_runners()

    for tool_name, res in updated.items():
        if not res.get("applicable") or tool_name not in runners:
            continue
        regions = res.get("regions") or []
        if not regions:
            continue

        runner = runners[tool_name]
        # Evaluate baseline on the exact target frame for apples-to-apples delta
        try:
            base_out = runner(rgb)
            if not base_out.get("applicable", True):
                continue
            baseline_score = float(base_out.get("fake_score", res.get("fake_score", 0.0)))
        except Exception as exc:
            logger.warning("Baseline verification failed for %s: %s", tool_name, exc)
            continue

        verified_regions: list[dict[str, Any]] = []
        discarded_count = 0

        for reg in regions:
            bbox = reg.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            masked_rgb = mask_region_on_image(rgb, bbox)
            try:
                masked_out = runner(masked_rgb)
                masked_score = (
                    float(masked_out.get("fake_score", baseline_score))
                    if masked_out.get("applicable", True)
                    else 0.0
                )
            except Exception as exc:
                logger.warning("Masked re-test failed for %s bbox=%s: %s", tool_name, bbox, exc)
                continue

            delta = round(baseline_score - masked_score, 4)
            is_verified = delta >= drop_threshold
            status = "VERIFIED" if is_verified else "UNSUPPORTED"

            summary["clues_checked"] += 1
            if is_verified:
                summary["clues_confirmed"] += 1
                verified_regions.append(reg)
            else:
                summary["clues_discarded"] += 1
                discarded_count += 1

            summary["details"].append(
                {
                    "tool": tool_name,
                    "bbox": list(bbox),
                    "region_score": float(reg.get("score", 0.0)),
                    "baseline_score": round(baseline_score, 4),
                    "masked_score": round(masked_score, 4),
                    "delta": delta,
                    "status": status,
                }
            )

        res["regions"] = verified_regions
        if discarded_count > 0 or verified_regions:
            res["evidence"].append(
                f"Self-verification for {tool_name}: {len(verified_regions)} region clue(s) VERIFIED, "
                f"{discarded_count} UNSUPPORTED clue(s) discarded (threshold delta >= {drop_threshold:.2f})."
            )
        # If all regions were spurious/unsupported, temper confidence slightly
        if regions and not verified_regions:
            res["confidence"] = round(max(0.15, float(res.get("confidence", 0.5)) * 0.72), 4)

    summary["summary_line"] = (
        f"Clues checked: {summary['clues_checked']}, "
        f"confirmed: {summary['clues_confirmed']}, "
        f"discarded: {summary['clues_discarded']}"
    )
    return updated, summary

