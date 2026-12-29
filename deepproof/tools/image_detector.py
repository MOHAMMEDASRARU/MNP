"""CLIP/ViT deepfake & AI-image detector with Grad-CAM heatmap and CLIP OOD scoring."""

from __future__ import annotations

import logging
import math
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    IMAGE_CLASSIFIER_MODEL_ID,
    REFERENCE_EMBEDDINGS_PATH,
)
from core.router import MediaContext
from tools.base import (
    MODEL_CACHE,
    clamp01,
    get_device,
    heatmap_to_overlay_and_regions,
    load_hf_local_first,
    make_tool_result,
)

logger = logging.getLogger("deepproof.tools.image_detector")

REAL_PROMPTS: tuple[str, ...] = (
    "a genuine unedited digital camera photograph of a real scene",
    "an authentic candid photograph with natural camera sensor grain",
    "a real unmodified human portrait photograph",
)

FAKE_PROMPTS: tuple[str, ...] = (
    "an AI-generated synthetic image created by a diffusion model or GAN",
    "a manipulated deepfake face swap or digital composite forgery",
    "synthetic CGI render or artificial AI artwork",
)


def _load_image_classifier() -> tuple[Any, Any, torch.device, int, int]:
    """Lazy-load HuggingFace ViT/Swin real-vs-fake image classifier."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    device = get_device()
    processor = load_hf_local_first(AutoImageProcessor.from_pretrained, IMAGE_CLASSIFIER_MODEL_ID)
    model = load_hf_local_first(
        AutoModelForImageClassification.from_pretrained, IMAGE_CLASSIFIER_MODEL_ID
    )
    model.to(device)
    model.eval()

    id2label = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
    fake_idx = 0
    real_idx = 1
    for idx, name in id2label.items():
        if any(tok in name for tok in ("artificial", "fake", "deepfake", "synthetic", "ai")):
            fake_idx = idx
        elif any(tok in name for tok in ("human", "real", "realism", "authentic")):
            real_idx = idx
    if fake_idx == real_idx and len(id2label) >= 2:
        real_idx = 1 - fake_idx

    return processor, model, device, fake_idx, real_idx


def _load_open_clip() -> tuple[Any, Any, torch.Tensor, torch.Tensor, torch.device]:
    """Lazy-load OpenCLIP ViT-B-32 model and precompute real/fake forensic prompt embeddings."""
    import open_clip

    device = get_device()
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, cache_dir=None
        )
    except Exception:
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained="openai"
        )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    model.to(device)
    model.eval()

    with torch.no_grad():
        real_tok = tokenizer(list(REAL_PROMPTS)).to(device)
        fake_tok = tokenizer(list(FAKE_PROMPTS)).to(device)
        real_feat = F.normalize(model.encode_text(real_tok), dim=-1).mean(dim=0)
        fake_feat = F.normalize(model.encode_text(fake_tok), dim=-1).mean(dim=0)
        real_feat = F.normalize(real_feat, dim=-1)
        fake_feat = F.normalize(fake_feat, dim=-1)

    return model, preprocess, real_feat, fake_feat, device


def _generate_seed_reference_images() -> list[Image.Image]:
    """Create a diverse natural-photo + portrait seed set for initial CLIP reference stats."""
    images: list[Image.Image] = []

    # Include genuine natural photographs bundled in scikit-image when available
    try:
        from skimage import data as skdata

        for loader_name in ("astronaut", "camera", "chelsea", "coffee", "cat", "rocket", "coins", "grass"):
            fn = getattr(skdata, loader_name, None)
            if fn is None:
                continue
            arr = fn()
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            images.append(Image.fromarray(arr.astype(np.uint8)).convert("RGB"))
    except Exception:
        pass

    h, w = 224, 224
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth landscapes / gradients with natural texture
    for seed_idx in range(4):
        rng = np.random.default_rng(100 + seed_idx)
        base = np.stack(
            [
                110 + 55 * np.sin(xx / (25 + 10 * seed_idx)) + rng.normal(0, 7, (h, w)),
                125 + 45 * np.cos(yy / (30 + 8 * seed_idx)) + rng.normal(0, 7, (h, w)),
                95 + 50 * np.sin((xx + yy) / (40 + 5 * seed_idx)) + rng.normal(0, 7, (h, w)),
            ],
            axis=-1,
        )
        images.append(Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)))

    # Portrait-like face ovals under varied illumination
    for seed_idx in range(4):
        rng = np.random.default_rng(200 + seed_idx)
        bg_val = 70 + seed_idx * 35
        arr = np.full((h, w, 3), bg_val, dtype=np.float32) + rng.normal(0, 6, (h, w, 3))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        skin = (185 - seed_idx * 15, 145 - seed_idx * 12, 125 - seed_idx * 10)
        cv2.ellipse(arr, (112, 112), (46, 62), 0, 0, 360, skin, -1)
        cv2.circle(arr, (94, 98), 7, (35, 30, 30), -1)
        cv2.circle(arr, (130, 98), 7, (35, 30, 30), -1)
        cv2.ellipse(arr, (112, 134), (16, 6), 0, 0, 360, (140, 75, 75), -1)
        images.append(Image.fromarray(arr))

    return images


def ensure_reference_embeddings(clip_model: Any, preprocess: Any, device: torch.device) -> dict[str, np.ndarray]:
    """Load or create reference CLIP embeddings archive ``data/reference_embeddings.npz``."""
    if REFERENCE_EMBEDDINGS_PATH.exists():
        data = np.load(REFERENCE_EMBEDDINGS_PATH)
        if "embeddings" in data and data["embeddings"].shape[0] > 0:
            return {k: data[k] for k in data.files}

    seed_imgs = _generate_seed_reference_images()
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for im in seed_imgs:
            x = preprocess(im).unsqueeze(0).to(device)
            feat = F.normalize(clip_model.encode_image(x), dim=-1).squeeze(0).cpu().numpy()
            vecs.append(feat.astype(np.float32))
    emb_matrix = np.stack(vecs, axis=0)
    centroid = emb_matrix.mean(axis=0)
    centroid /= float(np.linalg.norm(centroid) + 1e-8)

    REFERENCE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(REFERENCE_EMBEDDINGS_PATH, embeddings=emb_matrix, centroid=centroid)
    return {"embeddings": emb_matrix, "centroid": centroid}


def compute_clip_embedding_and_ood(image_rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return ``(embedding_512, clip_fake_prob, ood_score)`` using OpenCLIP ViT-B-32."""
    clip_model, preprocess, real_feat, fake_feat, device = MODEL_CACHE.get_or_load(
        "open_clip", _load_open_clip
    )
    pil_im = Image.fromarray(image_rgb)
    x = preprocess(pil_im).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = F.normalize(clip_model.encode_image(x), dim=-1).squeeze(0)
        sim_real = float((img_feat @ real_feat).item())
        sim_fake = float((img_feat @ fake_feat).item())
        # Temperature-scaled softmax over CLIP forensic text prompts
        logits = torch.tensor([sim_fake * 20.0, sim_real * 20.0])
        clip_fake_prob = float(torch.softmax(logits, dim=0)[0].item())

    emb_np = img_feat.cpu().numpy().astype(np.float32)
    ref_data = ensure_reference_embeddings(clip_model, preprocess, device)
    ref_embs = ref_data["embeddings"]
    sims = ref_embs @ emb_np
    max_sim = float(np.max(sims))
    ood_dist = clamp01(1.0 - max_sim)
    return emb_np, clip_fake_prob, ood_dist


def _compute_spatial_gradcam(
    processor: Any,
    model: Any,
    device: torch.device,
    pil_img: Image.Image,
    fake_idx: int,
    real_idx: int,
) -> tuple[float, np.ndarray]:
    """Run classifier forward+backward pass and compute Grad-CAM salience map."""
    inputs = processor(images=pil_img, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    pixel_values.requires_grad_(True)

    captured: dict[str, torch.Tensor] = {}
    handle = None

    target_module = None
    if hasattr(model, "swin") and hasattr(model.swin, "layernorm"):
        target_module = model.swin.layernorm
    elif hasattr(model, "vit") and hasattr(model.vit, "layernorm"):
        target_module = model.vit.layernorm

    if target_module is not None:

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                tensor.retain_grad()
                captured["act"] = tensor

        handle = target_module.register_forward_hook(_hook)

    try:
        model.zero_grad(set_to_none=True)
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits
        probs = torch.softmax(logits.detach(), dim=-1)
        fake_prob = float(probs[0, fake_idx].item())

        margin = logits[0, fake_idx] - logits[0, real_idx]
        margin.backward()

        cam_2d: np.ndarray | None = None
        act = captured.get("act")
        if act is not None and act.grad is not None:
            grad = act.grad.detach()
            # ViT includes [CLS] token at index 0; Swin tokens are purely spatial
            if act.shape[1] > 1 and int(math.isqrt(act.shape[1] - 1)) ** 2 == act.shape[1] - 1:
                act_sp = act.detach()[:, 1:, :]
                grad_sp = grad[:, 1:, :]
            else:
                act_sp = act.detach()
                grad_sp = grad

            n_tokens = act_sp.shape[1]
            side = int(math.isqrt(n_tokens))
            if side * side == n_tokens and side >= 2:
                weights = grad_sp.mean(dim=1, keepdim=True)
                cam = torch.relu((act_sp * weights).sum(dim=-1)).squeeze(0)
                if float(cam.max()) < 1e-8:
                    # Fall back to gradient magnitude across spatial tokens if ReLU kills signal
                    cam = grad_sp.abs().mean(dim=-1).squeeze(0)
                cam_2d = cam.reshape(side, side).cpu().numpy().astype(np.float32)

        if cam_2d is None and pixel_values.grad is not None:
            # Universal fallback: input gradient saliency
            inp_grad = pixel_values.grad.detach().abs().mean(dim=1).squeeze(0)
            cam_2d = inp_grad.cpu().numpy().astype(np.float32)

        if cam_2d is None:
            cam_2d = np.ones((7, 7), dtype=np.float32) * fake_prob

        return fake_prob, cam_2d
    finally:
        if handle is not None:
            handle.remove()
        model.zero_grad(set_to_none=True)


def analyze_image_array(
    image_rgb: np.ndarray,
    *,
    output_stem: str | None = None,
    save_heatmap: bool = True,
) -> dict[str, Any]:
    """Run CLIP/ViT image classification + Grad-CAM + OOD scoring on an RGB numpy array."""
    processor, model, device, fake_idx, real_idx = MODEL_CACHE.get_or_load(
        "image_classifier", _load_image_classifier
    )
    pil_im = Image.fromarray(image_rgb)
    clf_fake_prob, cam_2d = _compute_spatial_gradcam(
        processor, model, device, pil_im, fake_idx=fake_idx, real_idx=real_idx
    )
    _, clip_fake_prob, ood_score = compute_clip_embedding_and_ood(image_rgb)

    # Combine supervised deepfake classifier with CLIP forensic probe
    fake_score = clamp01(0.75 * clf_fake_prob + 0.25 * clip_fake_prob)
    # Confidence reflects decisiveness away from 0.50 and agreement between ViT + CLIP
    decisiveness = abs(fake_score - 0.5) * 2.0
    agreement = 1.0 - abs(clf_fake_prob - clip_fake_prob)
    confidence = clamp01(0.45 + 0.40 * decisiveness + 0.15 * agreement)

    evidence = [
        f"Pretrained ViT/Swin detector ({IMAGE_CLASSIFIER_MODEL_ID}) synthetic score: {clf_fake_prob:.2f}.",
        f"OpenCLIP ({CLIP_MODEL_NAME}) zero-shot forensic alignment fake score: {clip_fake_prob:.2f}.",
        f"CLIP embedding distance to reference manifold (OOD score): {ood_score:.3f}.",
    ]
    if fake_score >= 0.62:
        evidence.append("Visual classifier and Grad-CAM highlight texture/structural patterns linked to synthetic media.")
    elif fake_score <= 0.38:
        evidence.append("Visual features align predominantly with natural photographic statistics.")
    else:
        evidence.append("Visual classifier signals sit in an ambiguous middle band.")

    heatmap_path: str | None = None
    regions: list[dict[str, Any]] = []
    if save_heatmap:
        stem = output_stem or f"imgcam_{uuid.uuid4().hex[:8]}"
        heatmap_path, regions = heatmap_to_overlay_and_regions(
            image_rgb,
            cam_2d,
            output_stem=stem,
            colormap=cv2.COLORMAP_JET,
            alpha=0.45,
            threshold_quantile=0.78,
        )
    else:
        h, w = image_rgb.shape[:2]
        sal = cv2.resize(cam_2d, (w, h), interpolation=cv2.INTER_CUBIC)
        s_min, s_max = float(sal.min()), float(sal.max())
        sal_norm = (sal - s_min) / (s_max - s_min + 1e-8)
        thr = max(0.45, float(np.quantile(sal_norm, 0.78)))
        mask = (sal_norm >= thr).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours[:4]:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw * bh >= max(64, h * w * 0.015):
                regions.append(
                    {
                        "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                        "score": round(float(sal_norm[y : y + bh, x : x + bw].mean()), 4),
                    }
                )

    return make_tool_result(
        "image_detector",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=regions,
        heatmap_path=heatmap_path,
        ood_score=ood_score,
        error=None,
    )


def run_image_detector(ctx: MediaContext) -> dict[str, Any]:
    """Run CLIP/ViT forgery classifier + Grad-CAM on an image or sampled video frames."""
    if ctx.media_type == "audio":
        return make_tool_result(
            "image_detector",
            applicable=False,
            evidence=["Visual image detector does not apply to audio-only media."],
        )

    target_paths: list[str] = []
    if ctx.media_type == "image" and ctx.analysis_image_path:
        target_paths = [ctx.analysis_image_path]
    elif ctx.media_type == "video" and ctx.frame_paths:
        # Evaluate up to 6 evenly spaced keyframes across sampled video frames
        step = max(1, len(ctx.frame_paths) // 6)
        target_paths = ctx.frame_paths[::step][:6]

    if not target_paths:
        return make_tool_result(
            "image_detector",
            applicable=False,
            evidence=["No image or decoded video frames available for visual detection."],
        )

    per_frame: list[dict[str, Any]] = []
    for idx, p in enumerate(target_paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        res = analyze_image_array(
            rgb,
            output_stem=f"{ctx.case_id}_gradcam_f{idx:02d}",
            save_heatmap=(len(target_paths) == 1),
        )
        per_frame.append(res)

    if len(per_frame) == 1:
        return per_frame[0]

    best_idx = int(np.argmax([r["fake_score"] for r in per_frame]))
    if per_frame[best_idx]["heatmap_path"] is None:
        with Image.open(target_paths[best_idx]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        per_frame[best_idx] = analyze_image_array(
            rgb, output_stem=f"{ctx.case_id}_gradcam_best", save_heatmap=True
        )

    scores = [r["fake_score"] for r in per_frame]
    confs = [r["confidence"] for r in per_frame]
    oods = [r["ood_score"] for r in per_frame if r["ood_score"] is not None]

    fused_fake = 0.65 * float(np.mean(scores)) + 0.35 * float(np.max(scores))
    fused_conf = float(np.mean(confs))
    max_ood = float(np.max(oods)) if oods else None

    evidence = [
        f"Analyzed {len(per_frame)} evenly sampled video frames "
        f"(mean score={np.mean(scores):.2f}, peak frame #{best_idx + 1} score={np.max(scores):.2f})."
    ] + per_frame[best_idx]["evidence"]

    return make_tool_result(
        "image_detector",
        applicable=True,
        fake_score=fused_fake,
        confidence=fused_conf,
        evidence=evidence,
        regions=per_frame[best_idx]["regions"],
        heatmap_path=per_frame[best_idx]["heatmap_path"],
        ood_score=max_ood,
        error=None,
    )

