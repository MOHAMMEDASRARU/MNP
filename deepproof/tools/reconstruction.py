"""Stable Diffusion VAE reconstruction-error forensic test and error heatmap generator."""

from __future__ import annotations

import logging
import uuid
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from config import VAE_MODEL_ID
from core.router import MediaContext
from tools.base import (
    MODEL_CACHE,
    clamp01,
    get_device,
    heatmap_to_overlay_and_regions,
    load_hf_local_first,
    make_tool_result,
)

logger = logging.getLogger("deepproof.tools.reconstruction")


def _load_vae() -> tuple[Any, torch.device]:
    """Lazy-load and cache the pretrained Stable Diffusion AutoencoderKL."""
    from diffusers import AutoencoderKL

    device = get_device()
    vae = load_hf_local_first(AutoencoderKL.from_pretrained, VAE_MODEL_ID)
    vae.to(device)
    vae.eval()
    return vae, device


def _prepare_vae_tensor(image_rgb: np.ndarray, max_dim: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Resize RGB uint8 image to multiple-of-8 dims and normalize to [-1, 1] tensor."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    target_w = max(64, (int(round(w * scale)) // 8) * 8)
    target_h = max(64, (int(round(h * scale)) // 8) * 8)
    resized = cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor, (h, w)


def _high_freq_energy_ratio(gray_orig: np.ndarray, gray_recon: np.ndarray) -> float:
    """Measure retention of high-frequency spectral energy after VAE round-trip."""
    f_orig = np.abs(np.fft.fftshift(np.fft.fft2(gray_orig)))
    f_rec = np.abs(np.fft.fftshift(np.fft.fft2(gray_recon)))
    h, w = gray_orig.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = dist >= 0.35 * min(cy, cx)
    e_orig = float(f_orig[mask].mean()) + 1e-6
    e_rec = float(f_rec[mask].mean()) + 1e-6
    return e_rec / e_orig


def analyze_image_reconstruction(
    image_rgb: np.ndarray,
    *,
    output_stem: str | None = None,
    save_heatmap: bool = True,
) -> dict[str, Any]:
    """Run VAE reconstruction error analysis on an RGB uint8 numpy image."""
    vae, device = MODEL_CACHE.get_or_load("sd_vae", _load_vae)
    max_dim = 384 if device.type == "cuda" else 256
    tensor, (orig_h, orig_w) = _prepare_vae_tensor(image_rgb, max_dim=max_dim)
    tensor = tensor.to(device)

    with torch.no_grad():
        latents = vae.encode(tensor).latent_dist.mean
        recon = vae.decode(latents).sample

    # Compute pixel-level L1 error and spatial gradient residual
    err_l1 = (tensor - recon).abs().mean(dim=1).squeeze(0).detach().cpu().numpy()
    orig_01 = ((tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
    rec_01 = ((recon.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)

    gray_orig = cv2.cvtColor((orig_01 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_rec = cv2.cvtColor((rec_01 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gx_o = cv2.Sobel(gray_orig, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(gray_orig, cv2.CV_32F, 0, 1, ksize=3)
    gx_r = cv2.Sobel(gray_rec, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(gray_rec, cv2.CV_32F, 0, 1, ksize=3)
    grad_err = np.sqrt((gx_o - gx_r) ** 2 + (gy_o - gy_r) ** 2)

    # Combined normalized residual map highlighting local mismatch spikes
    combined_err = 0.65 * err_l1 + 0.35 * np.clip(grad_err, 0.0, 1.0)
    mean_l1 = float(err_l1.mean())
    p50 = float(np.percentile(combined_err, 50)) + 1e-6
    p95 = float(np.percentile(combined_err, 95))
    spike_ratio = p95 / p50

    # Patch-wise variance (6x6 blocks) detects spliced vs genuine regions
    gh, gw = combined_err.shape
    patch_means: list[float] = []
    step_y, step_x = max(1, gh // 6), max(1, gw // 6)
    for y in range(0, gh - step_y + 1, step_y):
        for x in range(0, gw - step_x + 1, step_x):
            patch_means.append(float(combined_err[y : y + step_y, x : x + step_x].mean()))
    patch_cv = float(np.std(patch_means) / (np.mean(patch_means) + 1e-6)) if patch_means else 0.0

    hf_ratio = _high_freq_energy_ratio(gray_orig, gray_rec)

    # Combine manifold-closeness (DIRE-like low L1) + splice anomaly (high patch variance / spike ratio)
    manifold_signal = clamp01((0.085 - mean_l1) / 0.060)  # high if VAE reconstructs unusually well
    splice_signal = clamp01((spike_ratio - 2.1) / 2.2) * 0.6 + clamp01((patch_cv - 0.38) / 0.55) * 0.4
    hf_signal = clamp01(abs(1.0 - hf_ratio - 0.28) / 0.45) if hf_ratio > 0.72 else 0.15

    fake_score = clamp01(0.45 * manifold_signal + 0.40 * splice_signal + 0.15 * hf_signal)
    # Confidence reflects signal strength and contrast clarity
    confidence = clamp01(0.42 + 0.38 * max(manifold_signal, splice_signal))

    evidence = [
        f"VAE ({VAE_MODEL_ID}) mean L1 reconstruction residual: {mean_l1:.4f}.",
        f"Local residual spike ratio (P95/P50): {spike_ratio:.2f}; 6x6 patch CV: {patch_cv:.2f}.",
        f"High-frequency spectral retention ratio after VAE pass: {hf_ratio:.2f}.",
    ]
    if manifold_signal >= 0.6:
        evidence.append(
            "Low global reconstruction residual indicates image aligns closely with latent diffusion manifold."
        )
    if splice_signal >= 0.55:
        evidence.append(
            "Elevated local reconstruction-error variance suggests possible spliced or inpainted boundaries."
        )

    heatmap_path: str | None = None
    regions: list[dict[str, Any]] = []
    if save_heatmap:
        stem = output_stem or f"recon_{uuid.uuid4().hex[:8]}"
        sal_full = cv2.resize(combined_err, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        heatmap_path, regions = heatmap_to_overlay_and_regions(
            image_rgb,
            sal_full,
            output_stem=stem,
            colormap=cv2.COLORMAP_INFERNO,
            alpha=0.45,
            threshold_quantile=0.84,
        )
    else:
        # Still extract regions if needed without writing PNG
        sal_full = cv2.resize(combined_err, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        s_min, s_max = float(sal_full.min()), float(sal_full.max())
        sal_norm = (sal_full - s_min) / (s_max - s_min + 1e-8)
        thr = max(0.45, float(np.quantile(sal_norm, 0.84)))
        mask = (sal_norm >= thr).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours[:4]:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh >= max(64, orig_h * orig_w * 0.015):
                regions.append(
                    {
                        "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                        "score": round(float(sal_norm[y : y + bh, x : x + bw].mean()), 4),
                    }
                )

    return make_tool_result(
        "reconstruction",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=regions,
        heatmap_path=heatmap_path,
        ood_score=None,
        error=None,
    )


def run_reconstruction_test(ctx: MediaContext) -> dict[str, Any]:
    """Run VAE reconstruction-error check on an image or sampled video keyframes."""
    if ctx.media_type == "audio":
        return make_tool_result(
            "reconstruction",
            applicable=False,
            evidence=["VAE reconstruction test applies only to images and video frames, not audio."],
        )

    target_paths: list[str] = []
    if ctx.media_type == "image" and ctx.analysis_image_path:
        target_paths = [ctx.analysis_image_path]
    elif ctx.media_type == "video" and ctx.frame_paths:
        # Sample up to 4 evenly spaced keyframes for fast, representative video reconstruction scoring
        step = max(1, len(ctx.frame_paths) // 4)
        target_paths = ctx.frame_paths[::step][:4]

    if not target_paths:
        return make_tool_result(
            "reconstruction",
            applicable=False,
            evidence=["No visual frames available for VAE reconstruction test."],
        )

    per_frame: list[dict[str, Any]] = []
    for idx, p in enumerate(target_paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        res = analyze_image_reconstruction(
            rgb,
            output_stem=f"{ctx.case_id}_recon_f{idx:02d}",
            save_heatmap=(idx == 0 or len(target_paths) == 1),
        )
        per_frame.append(res)

    if len(per_frame) == 1:
        return per_frame[0]

    # Pick highest fake-score frame for representative heatmap & regions
    best_idx = int(np.argmax([r["fake_score"] for r in per_frame]))
    if per_frame[best_idx]["heatmap_path"] is None:
        with Image.open(target_paths[best_idx]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        per_frame[best_idx] = analyze_image_reconstruction(
            rgb, output_stem=f"{ctx.case_id}_recon_best", save_heatmap=True
        )

    avg_fake = float(np.mean([r["fake_score"] for r in per_frame]))
    max_fake = float(np.max([r["fake_score"] for r in per_frame]))
    fused_fake = 0.65 * avg_fake + 0.35 * max_fake
    avg_conf = float(np.mean([r["confidence"] for r in per_frame]))

    evidence = [
        f"Evaluated VAE reconstruction residuals across {len(per_frame)} video keyframes "
        f"(mean score={avg_fake:.2f}, peak frame score={max_fake:.2f})."
    ] + per_frame[best_idx]["evidence"]

    return make_tool_result(
        "reconstruction",
        applicable=True,
        fake_score=fused_fake,
        confidence=avg_conf,
        evidence=evidence,
        regions=per_frame[best_idx]["regions"],
        heatmap_path=per_frame[best_idx]["heatmap_path"],
        ood_score=None,
        error=None,
    )

