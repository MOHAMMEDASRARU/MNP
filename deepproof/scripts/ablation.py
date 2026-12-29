"""Ablation and robustness evaluation suite for DeepProof-GenAI."""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import ANTHROPIC_API_KEY, OOD_THRESHOLD, OUTPUTS_DIR  # noqa: E402
from core.agent import (  # noqa: E402
    _run_claude_agent_loop,
    _run_deterministic_plan,
    run_detective_agent,
)
from core.calibration import calibrate_tool_outputs  # noqa: E402
from core.fusion import fuse_verdict  # noqa: E402
from core.router import MediaContext, route_media  # noqa: E402
from core.verifier import verify_suspicious_regions  # noqa: E402
from scripts.evaluate import load_manifest_items, summarize_variant_metrics  # noqa: E402
from tools.base import MODEL_CACHE  # noqa: E402
from tools.image_detector import analyze_image_array  # noqa: E402
from tools.physics_checker import analyze_image_physics  # noqa: E402
from tools.reconstruction import analyze_image_reconstruction  # noqa: E402
from tools.semantic_inspector import run_semantic_inspector  # noqa: E402

logger = logging.getLogger("deepproof.scripts.ablation")

SINGLE_TOOLS: tuple[str, ...] = (
    "image_detector",
    "reconstruction",
    "physics_checker",
    "metadata",
    "voice_detector",
    "lipsync",
    "factcheck",
    "semantic_inspector",
)


def _evaluate_fusion_variant(
    items_cache: list[dict[str, Any]],
    *,
    name: str,
    use_verification: bool = True,
    use_ood: bool = True,
    only_tool: str | None = None,
    include_semantic: bool = True,
    held_out_generator: str = "new",
) -> dict[str, Any]:
    """Score cached items under one ablation configuration."""
    records: list[dict[str, Any]] = []
    ood_thr = OOD_THRESHOLD if use_ood else 2.0

    for entry in items_cache:
        source_tools = entry["verified_tools"] if use_verification else entry["raw_tools"]
        verif_sum = entry["verification_summary"] if use_verification else None

        if only_tool is not None:
            t_res = source_tools.get(only_tool)
            if not t_res or not t_res.get("applicable"):
                continue
            subset_tools = {only_tool: t_res}
        else:
            subset_tools = {
                k: v
                for k, v in source_tools.items()
                if include_semantic or k != "semantic_inspector"
            }

        cal = calibrate_tool_outputs(subset_tools, ood_threshold=ood_thr)
        fusion = fuse_verdict(cal, verif_sum)
        records.append(
            {
                "file": entry["item"]["path"],
                "label": int(entry["item"]["label"]),
                "generator": entry["item"]["generator"],
                "pred_fake_prob": float(fusion["fused_fake_score"]),
                "confidence": float(fusion["confidence"]),
            }
        )

    if not records:
        return {
            "variant": name,
            "count": 0,
            "auc": None,
            "accuracy": None,
            "f1": None,
            "ece": None,
            "real_whatsapp_fpr": None,
            "real_filtered_fpr": None,
            "held_out_generator": held_out_generator,
            "held_out_recall": None,
            "mean_confidence": None,
            "note": "No applicable samples",
        }

    metrics = summarize_variant_metrics(records, held_out_generator=held_out_generator)
    return {
        "variant": name,
        "count": metrics["count"],
        "auc": metrics["auc"],
        "accuracy": metrics["accuracy"],
        "f1": metrics["f1"],
        "ece": metrics["ece"],
        "real_whatsapp_fpr": metrics["real_whatsapp_fpr"],
        "real_filtered_fpr": metrics["real_filtered_fpr"],
        "held_out_generator": metrics["held_out_generator"],
        "held_out_recall": metrics["held_out_recall"],
        "mean_confidence": round(float(np.mean([r["confidence"] for r in records])), 4),
        "note": "",
    }


def _perturb_rgb(image_rgb: np.ndarray, kind: str, level: float) -> np.ndarray:
    """Apply deterministic JPEG quality, downscale-upscale resize, or Gaussian noise perturbation."""
    pil_im = Image.fromarray(image_rgb)
    if kind == "jpeg":
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.asarray(decoded.convert("RGB"), dtype=np.uint8)

    if kind == "resize":
        scale = float(level)
        if scale >= 0.999:
            return image_rgb
        w, h = pil_im.size
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        small = pil_im.resize((nw, nh), Image.Resampling.BILINEAR)
        restored = small.resize((w, h), Image.Resampling.BICUBIC)
        return np.asarray(restored, dtype=np.uint8)

    if kind == "noise":
        sigma = float(level)
        if sigma <= 0.0:
            return image_rgb
        rng = np.random.default_rng(42)
        noisy = image_rgb.astype(np.float32) + rng.normal(0.0, sigma, size=image_rgb.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)

    return image_rgb


def run_robustness_curves(
    image_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate image pipeline robustness under JPEG quality, resize scale, and Gaussian noise."""
    if not image_items:
        return []

    loaded: list[tuple[dict[str, Any], np.ndarray]] = []
    for it in image_items:
        p = Path(it["path"])
        if not p.exists():
            continue
        with Image.open(p) as im:
            loaded.append((it, np.asarray(im.convert("RGB"), dtype=np.uint8)))

    if not loaded:
        return []

    sweeps: list[tuple[str, list[float | int]]] = [
        ("jpeg", [95, 75, 50, 30]),
        ("resize", [1.0, 0.75, 0.5, 0.25]),
        ("noise", [0, 5, 15, 25]),
    ]

    rows: list[dict[str, Any]] = []
    for p_kind, levels in sweeps:
        for lvl in levels:
            recs: list[dict[str, Any]] = []
            for item, rgb in loaded:
                pert = _perturb_rgb(rgb, p_kind, float(lvl))
                img_res = analyze_image_array(pert, save_heatmap=False)
                rec_res = analyze_image_reconstruction(pert, save_heatmap=False)
                phy_res = analyze_image_physics(pert, save_heatmap=False)
                tools = {
                    "image_detector": img_res,
                    "reconstruction": rec_res,
                    "physics_checker": phy_res,
                }
                cal = calibrate_tool_outputs(tools)
                fused = fuse_verdict(cal, None)
                recs.append(
                    {
                        "label": int(item["label"]),
                        "generator": item["generator"],
                        "pred_fake_prob": float(fused["fused_fake_score"]),
                    }
                )
            gc.collect()
            m = summarize_variant_metrics(recs)
            rows.append(
                {
                    "perturbation": p_kind,
                    "level": lvl,
                    "count": m["count"],
                    "auc": m["auc"],
                    "f1": m["f1"],
                    "ece": m["ece"],
                    "mean_real_score": round(
                        float(np.mean([r["pred_fake_prob"] for r in recs if r["label"] == 0])), 4
                    )
                    if any(r["label"] == 0 for r in recs)
                    else None,
                    "mean_fake_score": round(
                        float(np.mean([r["pred_fake_prob"] for r in recs if r["label"] == 1])), 4
                    )
                    if any(r["label"] == 1 for r in recs)
                    else None,
                }
            )
    return rows


def _save_ablation_plots(
    ablation_rows: list[dict[str, Any]],
    robust_rows: list[dict[str, Any]],
    eval_dir: Path,
) -> dict[str, str]:
    """Save CSV tables and PNG charts for ablations and robustness sweeps in outputs/eval/."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    ab_csv = eval_dir / "ablation_table.csv"
    ab_cols = [
        "variant",
        "count",
        "auc",
        "accuracy",
        "f1",
        "ece",
        "mean_confidence",
        "real_whatsapp_fpr",
        "real_filtered_fpr",
        "held_out_generator",
        "held_out_recall",
        "note",
    ]
    with ab_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ab_cols)
        w.writeheader()
        for r in ablation_rows:
            w.writerow({c: r.get(c) for c in ab_cols})
    artifacts["ablation_csv"] = str(ab_csv)

    rob_csv = eval_dir / "robustness_curves.csv"
    rob_cols = ["perturbation", "level", "count", "auc", "f1", "ece", "mean_real_score", "mean_fake_score"]
    with rob_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rob_cols)
        w.writeheader()
        for r in robust_rows:
            w.writerow({c: r.get(c) for c in rob_cols})
    artifacts["robustness_csv"] = str(rob_csv)

    # Plot 1: Ablation bar chart
    plot_rows = [r for r in ablation_rows if r["count"] and (r["auc"] is not None or r["f1"] is not None)]
    if plot_rows:
        ab_png = eval_dir / "ablation_comparison.png"
        labels = [r["variant"] for r in plot_rows]
        x = np.arange(len(labels))
        aucs = [float(r["auc"]) if r["auc"] is not None else 0.0 for r in plot_rows]
        f1s = [float(r["f1"]) if r["f1"] is not None else 0.0 for r in plot_rows]
        eces = [float(r["ece"]) if r["ece"] is not None else 0.0 for r in plot_rows]

        fig, ax = plt.subplots(figsize=(max(7.5, 1.15 * len(labels)), 4.6))
        try:
            w_bar = 0.25
            ax.bar(x - w_bar, aucs, width=w_bar, label="AUC", color="#14b8a6")
            ax.bar(x, f1s, width=w_bar, label="F1", color="#3b82f6")
            ax.bar(x + w_bar, eces, width=w_bar, label="ECE (lower better)", color="#f59e0b")
            ax.set_xticks(x, labels, rotation=28, ha="right", fontsize=8.5)
            ax.set_ylim(0.0, 1.08)
            ax.set_ylabel("Score")
            ax.set_title("DeepProof-GenAI Component Ablations")
            ax.legend(loc="upper right", fontsize=8.5)
            ax.grid(True, axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(str(ab_png), dpi=130)
            artifacts["ablation_png"] = str(ab_png)
        finally:
            plt.close(fig)

    # Plot 2: 3-panel robustness curves
    if robust_rows:
        rob_png = eval_dir / "robustness_curves.png"
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
        try:
            for ax, (p_kind, title) in zip(
                axes,
                [("jpeg", "JPEG Quality"), ("resize", "Resize Scale"), ("noise", "Gaussian Noise Sigma")],
            ):
                sub = [r for r in robust_rows if r["perturbation"] == p_kind]
                xs = [float(r["level"]) for r in sub]
                aucs = [float(r["auc"]) if r["auc"] is not None else np.nan for r in sub]
                f1s = [float(r["f1"]) if r["f1"] is not None else np.nan for r in sub]
                eces = [float(r["ece"]) if r["ece"] is not None else np.nan for r in sub]
                ax.plot(xs, aucs, "o-", label="AUC", color="#14b8a6")
                ax.plot(xs, f1s, "s-", label="F1", color="#3b82f6")
                ax.plot(xs, eces, "^--", label="ECE", color="#f59e0b")
                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.set_ylim(0.0, 1.05)
                ax.grid(True, alpha=0.25)
                ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(str(rob_png), dpi=130)
            artifacts["robustness_png"] = str(rob_png)
        finally:
            plt.close(fig)

    return artifacts


def _format_markdown_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(str(r.get(c) if r.get(c) is not None else "N/A") for c in cols) + " |"
        for r in rows
    ]
    return "\n".join([hdr, sep, *body])


def run_ablation_suite(
    manifest_path: Path,
    *,
    split: str = "test",
    media: str = "all",
    held_out_generator: str = "new",
    eval_dir: Path = OUTPUTS_DIR / "eval",
) -> dict[str, Any]:
    """Execute full ablation suite + JPEG/resize/noise robustness curves and save reports."""
    items = load_manifest_items(manifest_path, split=split, media=media)
    items_cache: list[dict[str, Any]] = []

    for item in items:
        ctx = route_media(item["path"])
        raw_tools, _, _, _ = _run_deterministic_plan(ctx)
        if ANTHROPIC_API_KEY and ctx.media_type in {"image", "video"}:
            raw_tools["semantic_inspector"] = run_semantic_inspector(ctx)
        ver_tools, ver_sum = verify_suspicious_regions(ctx, raw_tools)
        items_cache.append(
            {
                "item": item,
                "ctx": ctx,
                "raw_tools": raw_tools,
                "verified_tools": ver_tools,
                "verification_summary": ver_sum,
            }
        )

    # Release heavy audio models (Whisper / XLSR Wav2Vec2) before image robustness sweeps
    with MODEL_CACHE._lock:
        for k in list(MODEL_CACHE._store.keys()):
            if k not in {"image_classifier", "open_clip", "sd_vae", "mediapipe_face_landmarker", "haar_cascades"}:
                MODEL_CACHE._store.pop(k, None)
    gc.collect()

    ablation_rows: list[dict[str, Any]] = []
    # Full deterministic system
    ablation_rows.append(
        _evaluate_fusion_variant(
            items_cache,
            name="full_system",
            use_verification=True,
            use_ood=True,
            held_out_generator=held_out_generator,
        )
    )
    # (a) Single tools
    for tool_name in SINGLE_TOOLS:
        ablation_rows.append(
            _evaluate_fusion_variant(
                items_cache,
                name=f"single:{tool_name}",
                use_verification=True,
                use_ood=True,
                only_tool=tool_name,
                held_out_generator=held_out_generator,
            )
        )
    # (b) Without self-verification
    ablation_rows.append(
        _evaluate_fusion_variant(
            items_cache,
            name="no_self_verification",
            use_verification=False,
            use_ood=True,
            held_out_generator=held_out_generator,
        )
    )
    # (c) Without OOD penalty
    ablation_rows.append(
        _evaluate_fusion_variant(
            items_cache,
            name="no_ood_penalty",
            use_verification=True,
            use_ood=False,
            held_out_generator=held_out_generator,
        )
    )
    # (d) Without semantic inspector
    ablation_rows.append(
        _evaluate_fusion_variant(
            items_cache,
            name="no_semantic_inspector",
            use_verification=True,
            use_ood=True,
            include_semantic=False,
            held_out_generator=held_out_generator,
        )
    )
    # (e) Claude Agent vs Deterministic Fusion
    if ANTHROPIC_API_KEY and items_cache:
        agent_records: list[dict[str, Any]] = []
        for entry in items_cache:
            res = run_detective_agent(entry["ctx"], language="en")
            agent_records.append(
                {
                    "file": entry["item"]["path"],
                    "label": int(entry["item"]["label"]),
                    "generator": entry["item"]["generator"],
                    "pred_fake_prob": float(res["fused_fake_score"]),
                    "confidence": float(res["confidence"]),
                }
            )
        m_agent = summarize_variant_metrics(agent_records, held_out_generator=held_out_generator)
        ablation_rows.append(
            {
                "variant": "claude_agent",
                "count": m_agent["count"],
                "auc": m_agent["auc"],
                "accuracy": m_agent["accuracy"],
                "f1": m_agent["f1"],
                "ece": m_agent["ece"],
                "real_whatsapp_fpr": m_agent["real_whatsapp_fpr"],
                "real_filtered_fpr": m_agent["real_filtered_fpr"],
                "held_out_generator": m_agent["held_out_generator"],
                "held_out_recall": m_agent["held_out_recall"],
                "mean_confidence": round(float(np.mean([r["confidence"] for r in agent_records])), 4),
                "note": "live Claude API",
            }
        )
    else:
        ablation_rows.append(
            {
                "variant": "claude_agent",
                "count": 0,
                "auc": None,
                "accuracy": None,
                "f1": None,
                "ece": None,
                "real_whatsapp_fpr": None,
                "real_filtered_fpr": None,
                "held_out_generator": held_out_generator,
                "held_out_recall": None,
                "mean_confidence": None,
                "note": "ANTHROPIC_API_KEY unset",
            }
        )

    # Robustness curves across image items (fall back to all manifest images if split lacks both real+fake images)
    logger.info("Finished %d ablation variants; running robustness curves...", len(ablation_rows))
    img_items = [it for it in items if it.get("media") == "image"]
    robust_scope = split
    has_both_classes = len({int(it["label"]) for it in img_items}) > 1
    if not has_both_classes:
        all_img = load_manifest_items(manifest_path, split="all", media="image")
        if len(all_img) > len(img_items):
            img_items = all_img
            robust_scope = f"{split}->all_images"
    robust_rows = run_robustness_curves(img_items)
    logger.info("Finished robustness curves (%d rows); writing CSV/PNG/MD...", len(robust_rows))

    artifacts = _save_ablation_plots(ablation_rows, robust_rows, eval_dir=eval_dir)

    results_md_path = eval_dir / "results.md"
    ab_cols = ["variant", "count", "auc", "f1", "ece", "mean_confidence", "real_whatsapp_fpr", "real_filtered_fpr", "held_out_recall", "note"]
    rob_cols = ["perturbation", "level", "count", "auc", "f1", "ece", "mean_real_score", "mean_fake_score"]

    md_lines = [
        "# DeepProof-GenAI Ablation & Robustness Results",
        "",
        f"- **Manifest:** `{manifest_path}` | **Split:** `{split}` | **Media:** `{media}` | **Items:** `{len(items)}`",
        f"- **Robustness Sweep Images:** `{len(img_items)}` (scope: `{robust_scope}`)",
        "",
        "## 1. Component & Single-Tool Ablations",
        "",
        _format_markdown_table(ablation_rows, ab_cols),
        "",
        "## 2. Image Robustness Curves (JPEG Quality, Resize, Gaussian Noise)",
        "",
        _format_markdown_table(robust_rows, rob_cols) if robust_rows else "_No image items available for robustness sweep._",
        "",
        "## 3. Artifacts",
        *[f"- `{k}`: `{v}`" for k, v in artifacts.items()],
        "",
    ]
    results_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    artifacts["results_md"] = str(results_md_path)

    return {
        "split": split,
        "media": media,
        "count": len(items),
        "ablation_rows": ablation_rows,
        "robustness_rows": robust_rows,
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepProof-GenAI ablations and robustness curves.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT_DIR / "data" / "manifest.csv",
        help="Manifest CSV path (default: deepproof/data/manifest.csv).",
    )
    parser.add_argument("--split", type=str, default="test", help="Manifest split (default: test).")
    parser.add_argument(
        "--media",
        type=str,
        default="all",
        choices=("all", "image", "audio", "video"),
        help="Media filter (default: all).",
    )
    parser.add_argument(
        "--held-out-generator",
        type=str,
        default="new",
        help="Generator name treated as held-out in recall column (default: new).",
    )
    parser.add_argument("--eval-dir", type=Path, default=OUTPUTS_DIR / "eval", help="Output folder for CSV/PNG/MD.")
    args = parser.parse_args()

    m_path = args.manifest if args.manifest.is_absolute() else (ROOT_DIR / args.manifest)
    eval_dir = args.eval_dir if args.eval_dir.is_absolute() else (ROOT_DIR / args.eval_dir)

    summary = run_ablation_suite(
        m_path,
        split=args.split,
        media=args.media,
        held_out_generator=args.held_out_generator,
        eval_dir=eval_dir,
    )

    print(f"=== Ablation Table (split={summary['split']}, media={summary['media']}, n={summary['count']}) ===")
    print(
        f"{'Variant':<26} {'N':>4} {'AUC':>7} {'F1':>7} {'ECE':>7} {'Conf':>7} "
        f"{'WA_FPR':>7} {'FLT_FPR':>8} {'HoldRec':>8}  Note"
    )
    for r in summary["ablation_rows"]:
        print(
            f"{str(r['variant']):<26} {str(r['count']):>4} "
            f"{str(r['auc'] if r['auc'] is not None else 'N/A'):>7} "
            f"{str(r['f1'] if r['f1'] is not None else 'N/A'):>7} "
            f"{str(r['ece'] if r['ece'] is not None else 'N/A'):>7} "
            f"{str(r['mean_confidence'] if r['mean_confidence'] is not None else 'N/A'):>7} "
            f"{str(r['real_whatsapp_fpr'] if r['real_whatsapp_fpr'] is not None else 'N/A'):>7} "
            f"{str(r['real_filtered_fpr'] if r['real_filtered_fpr'] is not None else 'N/A'):>8} "
            f"{str(r['held_out_recall'] if r['held_out_recall'] is not None else 'N/A'):>8}  {r['note']}"
        )

    print("\n=== Robustness Curves ===")
    print(f"{'Perturb':<10} {'Level':>7} {'N':>4} {'AUC':>7} {'F1':>7} {'ECE':>7} {'RealMean':>9} {'FakeMean':>9}")
    for r in summary["robustness_rows"]:
        print(
            f"{r['perturbation']:<10} {str(r['level']):>7} {str(r['count']):>4} "
            f"{str(r['auc'] if r['auc'] is not None else 'N/A'):>7} "
            f"{str(r['f1'] if r['f1'] is not None else 'N/A'):>7} "
            f"{str(r['ece'] if r['ece'] is not None else 'N/A'):>7} "
            f"{str(r['mean_real_score'] if r['mean_real_score'] is not None else 'N/A'):>9} "
            f"{str(r['mean_fake_score'] if r['mean_fake_score'] is not None else 'N/A'):>9}"
        )
    print(f"\nSaved artifacts: {json.dumps(summary['artifacts'], indent=2)}")


if __name__ == "__main__":
    main()

