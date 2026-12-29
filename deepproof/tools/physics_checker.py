"""Facial physics consistency checker: lighting direction, eye specular highlights, and face-boundary seams."""

from __future__ import annotations

import logging
import math
import uuid
from typing import Any

import cv2
import numpy as np
from PIL import Image

from core.router import MediaContext
from tools.base import clamp01, heatmap_to_overlay_and_regions, make_tool_result
from tools.face_utils import FaceObservation, detect_primary_face

logger = logging.getLogger("deepproof.tools.physics_checker")


def _sample_patch_luminance(gray: np.ndarray, pt: tuple[int, int], radius: int = 10) -> float:
    h, w = gray.shape
    x, y = pt
    x1, x2 = max(0, x - radius), min(w, x + radius + 1)
    y1, y2 = max(0, y - radius), min(h, y + radius + 1)
    patch = gray[y1:y2, x1:x2]
    return float(patch.mean()) if patch.size else 0.0


def _check_lighting_consistency(gray: np.ndarray, face: FaceObservation) -> tuple[float, str]:
    """Compare face shading gradient vector against background illumination gradient."""
    h, w = gray.shape
    x1, y1, x2, y2 = face.bbox

    l_cheek = _sample_patch_luminance(gray, face.left_cheek_pt)
    r_cheek = _sample_patch_luminance(gray, face.right_cheek_pt)
    forehead = _sample_patch_luminance(gray, face.forehead_pt)
    chin = _sample_patch_luminance(gray, face.chin_pt)

    face_vx = r_cheek - l_cheek
    face_vy = chin - forehead
    face_mag = math.hypot(face_vx, face_vy)

    # Background quadrants outside face bbox
    left_bg = gray[:, : max(1, x1)].mean() if x1 > 10 else float(gray[:, : max(1, w // 5)].mean())
    right_bg = gray[:, min(w - 1, x2) :].mean() if x2 < w - 10 else float(gray[:, min(w - 1, 4 * w // 5) :].mean())
    top_bg = gray[: max(1, y1), :].mean() if y1 > 10 else float(gray[: max(1, h // 5), :].mean())
    bot_bg = gray[min(h - 1, y2) :, :].mean() if y2 < h - 10 else float(gray[min(h - 1, 4 * h // 5) :, :].mean())

    bg_vx = float(right_bg - left_bg)
    bg_vy = float(bot_bg - top_bg)
    bg_mag = math.hypot(bg_vx, bg_vy)

    if face_mag < 5.0 or bg_mag < 5.0:
        return 0.18, f"Diffuse lighting (face gradient={face_mag:.1f}, background gradient={bg_mag:.1f}); low directional contrast."

    cos_sim = (face_vx * bg_vx + face_vy * bg_vy) / (face_mag * bg_mag + 1e-6)
    cos_sim = max(-1.0, min(1.0, cos_sim))
    angle_deg = math.degrees(math.acos(cos_sim))
    anomaly = clamp01((angle_deg - 45.0) / 110.0)
    note = f"Face-vs-background illumination angle discrepancy: {angle_deg:.1f} deg (anomaly={anomaly:.2f})."
    return anomaly, note


def _find_eye_catchlight(gray: np.ndarray, box: list[int]) -> tuple[bool, tuple[float, float], float]:
    """Detect normalized specular highlight centroid inside an eye bounding box."""
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size < 16:
        return False, (0.0, 0.0), 0.0
    p92 = float(np.percentile(crop, 92))
    if p92 < 120.0:
        return False, (0.0, 0.0), p92
    mask = crop >= max(120.0, p92)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return False, (0.0, 0.0), p92
    ch, cw = crop.shape
    cx = float(xs.mean()) / max(1.0, cw - 1) - 0.5
    cy = float(ys.mean()) / max(1.0, ch - 1) - 0.5
    return True, (cx, cy), float(crop[ys, xs].mean())


def _check_eye_specular(gray: np.ndarray, face: FaceObservation) -> tuple[float, str]:
    """Compare specular catchlights between left and right eyes."""
    has_l, pos_l, val_l = _find_eye_catchlight(gray, face.left_eye_bbox)
    has_r, pos_r, val_r = _find_eye_catchlight(gray, face.right_eye_bbox)

    if not has_l and not has_r:
        return 0.25, "No strong corneal specular catchlights visible in either eye."
    if has_l != has_r:
        return 0.65, "Corneal catchlight appears in only one eye (possible lighting or synthesis asymmetry)."

    pos_diff = math.hypot(pos_l[0] - pos_r[0], pos_l[1] - pos_r[1])
    bright_ratio = min(val_l, val_r) / (max(val_l, val_r) + 1e-6)
    anomaly = clamp01(0.70 * clamp01((pos_diff - 0.22) / 0.45) + 0.30 * clamp01((0.78 - bright_ratio) / 0.45))
    note = (
        f"Eye catchlight offset delta={pos_diff:.2f}, brightness consistency={bright_ratio:.2f} "
        f"(anomaly={anomaly:.2f})."
    )
    return anomaly, note


def _check_boundary_seam(image_rgb: np.ndarray, face: FaceObservation) -> tuple[float, str]:
    """Check high-pass texture and chrominance residual discontinuities across the face boundary."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = face.bbox
    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    gray = ycrcb[:, :, 0]
    chroma = ycrcb[:, :, 1] + ycrcb[:, :, 2]

    lap_gray = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_chroma = np.abs(cv2.Laplacian(chroma, cv2.CV_32F, ksize=3))

    # Inner core vs boundary collar
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    ix1, iy1 = x1 + int(0.18 * bw), y1 + int(0.18 * bh)
    ix2, iy2 = x2 - int(0.18 * bw), y2 - int(0.18 * bh)

    inner_mask = np.zeros((h, w), dtype=bool)
    inner_mask[iy1:iy2, ix1:ix2] = True

    ox1, oy1 = max(0, x1 - int(0.10 * bw)), max(0, y1 - int(0.10 * bh))
    ox2, oy2 = min(w, x2 + int(0.10 * bw)), min(h, y2 + int(0.10 * bh))
    collar_mask = np.zeros((h, w), dtype=bool)
    collar_mask[oy1:oy2, ox1:ox2] = True
    collar_mask[y1 + 4 : max(y1 + 5, y2 - 4), x1 + 4 : max(x1 + 5, x2 - 4)] = False

    inner_sharp = float(lap_gray[inner_mask].mean()) if np.any(inner_mask) else 1.0
    collar_sharp = float(lap_gray[collar_mask].mean()) if np.any(collar_mask) else inner_sharp
    inner_chroma = float(lap_chroma[inner_mask].mean()) if np.any(inner_mask) else 1.0
    collar_chroma = float(lap_chroma[collar_mask].mean()) if np.any(collar_mask) else inner_chroma

    sharp_ratio = abs(math.log((collar_sharp + 1.0) / (inner_sharp + 1.0)))
    chroma_ratio = abs(math.log((collar_chroma + 1.0) / (inner_chroma + 1.0)))

    anomaly = clamp01(0.55 * clamp01((sharp_ratio - 0.35) / 0.85) + 0.45 * clamp01((chroma_ratio - 0.30) / 0.75))
    note = (
        f"Face-boundary vs inner-skin texture ratio={sharp_ratio:.2f}, chrominance noise delta={chroma_ratio:.2f} "
        f"(anomaly={anomaly:.2f})."
    )
    return anomaly, note


def analyze_image_physics(
    image_rgb: np.ndarray,
    *,
    output_stem: str | None = None,
    save_heatmap: bool = True,
) -> dict[str, Any]:
    """Run MediaPipe/OpenCV physics checks on a single RGB numpy image."""
    face = detect_primary_face(image_rgb)
    if face is None:
        return make_tool_result(
            "physics_checker",
            applicable=False,
            evidence=["No human face detected in image for lighting, eye catchlight, and boundary physics checks."],
        )

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    light_anom, light_note = _check_lighting_consistency(gray, face)
    eye_anom, eye_note = _check_eye_specular(gray, face)
    seam_anom, seam_note = _check_boundary_seam(image_rgb, face)

    fake_score = clamp01(0.35 * light_anom + 0.35 * eye_anom + 0.30 * seam_anom)
    confidence = clamp01(0.45 + 0.35 * max(light_anom, eye_anom, seam_anom))
    if face.backend == "opencv_haar":
        confidence = clamp01(confidence * 0.85)

    # Paint spatial physics anomaly map over inspected facial features
    h, w = image_rgb.shape[:2]
    sal = np.zeros((h, w), dtype=np.float32)
    fx1, fy1, fx2, fy2 = face.bbox
    sal[fy1:fy2, fx1:fx2] = max(0.15, light_anom * 0.75)

    # Highlight boundary collar
    bw, bh = max(4, fx2 - fx1), max(4, fy2 - fy1)
    cv2.rectangle(sal, (fx1, fy1), (fx2, fy2), float(max(0.25, seam_anom)), thickness=max(4, min(bw, bh) // 10))
    # Highlight left & right eyes
    for eye_box in (face.left_eye_bbox, face.right_eye_bbox):
        ex1, ey1, ex2, ey2 = eye_box
        sal[ey1:ey2, ex1:ex2] = np.maximum(sal[ey1:ey2, ex1:ex2], max(0.25, eye_anom))

    sal = cv2.GaussianBlur(sal, (15, 15), 0)

    heatmap_path: str | None = None
    regions: list[dict[str, Any]] = []
    if save_heatmap:
        stem = output_stem or f"physics_{uuid.uuid4().hex[:8]}"
        heatmap_path, regions = heatmap_to_overlay_and_regions(
            image_rgb,
            sal,
            output_stem=stem,
            colormap=cv2.COLORMAP_JET,
            alpha=0.40,
            threshold_quantile=0.84,
            min_area_ratio=0.008,
        )
    if not regions:
        # Provide primary face/eye regions so verifier can inspect them
        regions = [
            {"bbox": face.bbox, "score": round(fake_score, 4)},
            {"bbox": face.left_eye_bbox, "score": round(eye_anom, 4)},
            {"bbox": face.right_eye_bbox, "score": round(eye_anom, 4)},
        ]

    evidence = [
        f"Face landmarks backend: {face.backend} (face bbox={face.bbox}).",
        light_note,
        eye_note,
        seam_note,
    ]

    return make_tool_result(
        "physics_checker",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=regions,
        heatmap_path=heatmap_path,
        ood_score=None,
        error=None,
    )


def run_physics_checker(ctx: MediaContext) -> dict[str, Any]:
    """Run facial physics checks on an image or sampled video frames."""
    if ctx.media_type == "audio":
        return make_tool_result(
            "physics_checker",
            applicable=False,
            evidence=["Facial physics checker applies only to visual media with faces, not audio."],
        )

    target_paths: list[str] = []
    if ctx.media_type == "image" and ctx.analysis_image_path:
        target_paths = [ctx.analysis_image_path]
    elif ctx.media_type == "video" and ctx.frame_paths:
        step = max(1, len(ctx.frame_paths) // 6)
        target_paths = ctx.frame_paths[::step][:6]

    if not target_paths:
        return make_tool_result(
            "physics_checker",
            applicable=False,
            evidence=["No visual frames available for facial physics verification."],
        )

    applicable_results: list[dict[str, Any]] = []
    applicable_paths: list[str] = []
    for idx, p in enumerate(target_paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        res = analyze_image_physics(
            rgb, output_stem=f"{ctx.case_id}_physics_f{idx:02d}", save_heatmap=(len(target_paths) == 1)
        )
        if res["applicable"]:
            applicable_results.append(res)
            applicable_paths.append(p)

    if not applicable_results:
        return make_tool_result(
            "physics_checker",
            applicable=False,
            evidence=["No human face detected in any sampled frame for facial physics verification."],
        )

    if len(applicable_results) == 1:
        if applicable_results[0]["heatmap_path"] is None:
            with Image.open(applicable_paths[0]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            applicable_results[0] = analyze_image_physics(
                rgb, output_stem=f"{ctx.case_id}_physics_best", save_heatmap=True
            )
        return applicable_results[0]

    best_idx = int(np.argmax([r["fake_score"] for r in applicable_results]))
    if applicable_results[best_idx]["heatmap_path"] is None:
        with Image.open(applicable_paths[best_idx]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        applicable_results[best_idx] = analyze_image_physics(
            rgb, output_stem=f"{ctx.case_id}_physics_best", save_heatmap=True
        )

    avg_fake = float(np.mean([r["fake_score"] for r in applicable_results]))
    max_fake = float(np.max([r["fake_score"] for r in applicable_results]))
    fused_fake = clamp01(0.65 * avg_fake + 0.35 * max_fake)
    avg_conf = float(np.mean([r["confidence"] for r in applicable_results]))

    evidence = [
        f"Evaluated facial physics across {len(applicable_results)}/{len(target_paths)} sampled frames with faces "
        f"(mean={avg_fake:.2f}, peak={max_fake:.2f})."
    ] + applicable_results[best_idx]["evidence"]

    return make_tool_result(
        "physics_checker",
        applicable=True,
        fake_score=fused_fake,
        confidence=avg_conf,
        evidence=evidence,
        regions=applicable_results[best_idx]["regions"],
        heatmap_path=applicable_results[best_idx]["heatmap_path"],
        ood_score=None,
        error=None,
    )

