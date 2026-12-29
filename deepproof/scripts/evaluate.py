"""Evaluation script computing AUC, F1, Accuracy, ECE, confusion matrix, and modality breakdowns."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import OUTPUTS_DIR  # noqa: E402
from core.agent import run_detective_agent  # noqa: E402
from core.router import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, route_media  # noqa: E402

MEDIA_EXTS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
EVAL_TOOLS: tuple[str, ...] = (
    "image_detector",
    "reconstruction",
    "physics_checker",
    "semantic_inspector",
    "metadata",
    "asr",
    "voice_detector",
    "lipsync",
    "factcheck",
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask] == (y_prob[mask] >= 0.5).astype(int)))
        conf = float(np.mean(np.maximum(y_prob[mask], 1.0 - y_prob[mask])))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def discover_labeled_files(dataset_dir: Path) -> list[dict[str, Any]]:
    """Scan ``dataset_dir/real/...`` (label=0) and ``dataset_dir/fake/[<generator>/]...`` (label=1)."""
    items: list[dict[str, Any]] = []
    real_dir = dataset_dir / "real"
    fake_dir = dataset_dir / "fake"

    if real_dir.exists():
        for p in sorted(real_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                items.append({"path": p, "label": 0, "generator": "real"})

    if fake_dir.exists():
        for p in sorted(fake_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                rel = p.relative_to(fake_dir)
                gen = rel.parts[0] if len(rel.parts) > 1 else "unknown_generator"
                items.append({"path": p, "label": 1, "generator": gen})

    return items


def load_manifest_items(
    manifest_path: Path,
    *,
    split: str = "test",
    media: str = "all",
) -> list[dict[str, Any]]:
    """Load labeled items filtered by ``split`` and ``media`` from a manifest CSV."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    items: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row_split = str(row.get("split", "")).strip().lower()
            row_media = str(row.get("media", "")).strip().lower()
            if split != "all" and row_split != split.lower():
                continue
            if media != "all" and row_media != media.lower():
                continue
            raw_path = Path(str(row["path"]).strip())
            full_path = raw_path if raw_path.is_absolute() else (ROOT_DIR / raw_path)
            raw_lbl = str(row.get("label", "real")).strip().lower()
            lbl = 1 if raw_lbl in {"1", "fake", "spoof"} else 0
            items.append(
                {
                    "path": full_path,
                    "label": lbl,
                    "generator": str(row.get("generator", "unknown")).strip() or "unknown",
                    "media": row_media or "unknown",
                    "degraded": str(row.get("degraded", "false")).strip().lower() == "true",
                    "split": row_split or "unknown",
                    "language": str(row.get("language", "")).strip().lower() or "unknown",
                    "codec": str(row.get("codec", "")).strip().lower() or "unknown",
                    "compressed": str(row.get("compressed", "false")).strip().lower() == "true",
                }
            )
    return items


def _binary_slice_metrics(subset: list[dict[str, Any]], prob_key: str = "pred_fake_prob") -> dict[str, Any]:
    """Compute binary AUC, accuracy, F1, ECE, recall, and FPR on a slice of records."""
    if not subset:
        return {"count": 0, "auc": None, "accuracy": None, "f1": None, "ece": None, "recall": None, "fpr": None}

    y_true = np.array([int(r["label"]) for r in subset], dtype=int)
    y_prob = np.array([float(r[prob_key]) for r in subset], dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)

    auc = round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else None
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
    ece = round(compute_ece(y_true, y_prob), 4)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    recall = round(float(np.mean(y_pred[pos_mask] == 1)), 4) if np.any(pos_mask) else None
    fpr = round(float(np.mean(y_pred[neg_mask] == 1)), 4) if np.any(neg_mask) else None

    return {
        "count": len(subset),
        "real_count": int(np.sum(neg_mask)),
        "fake_count": int(np.sum(pos_mask)),
        "auc": auc,
        "accuracy": acc,
        "f1": f1,
        "ece": ece,
        "recall": recall,
        "fpr": fpr,
    }


def summarize_variant_metrics(
    records: list[dict[str, Any]],
    *,
    prob_key: str = "pred_fake_prob",
    held_out_generator: str = "new",
) -> dict[str, Any]:
    """Compute overall AUC/F1/ECE, real_whatsapp/real_filtered FPR, and held-out generator recall."""
    base = _binary_slice_metrics(records, prob_key=prob_key)

    def _group_fpr(group_name: str) -> float | None:
        sub = [r for r in records if int(r["label"]) == 0 and str(r.get("generator", "")).lower() == group_name]
        if not sub:
            return None
        fp = sum(1 for r in sub if float(r[prob_key]) >= 0.5)
        return round(float(fp) / float(len(sub)), 4)

    held_out_rows = [
        r for r in records if int(r["label"]) == 1 and str(r.get("generator", "")).lower() == held_out_generator.lower()
    ]
    if not held_out_rows:
        # Fall back to 'tts' / 'spliced' only if requested held-out tag isn't present in small demo sets
        alt_gens = sorted({str(r.get("generator", "")).lower() for r in records if int(r["label"]) == 1})
        held_label = alt_gens[-1] if alt_gens else held_out_generator
        held_out_rows = [
            r for r in records if int(r["label"]) == 1 and str(r.get("generator", "")).lower() == held_label
        ]
    else:
        held_label = held_out_generator

    held_recall = (
        round(float(np.mean([float(r[prob_key]) >= 0.5 for r in held_out_rows])), 4)
        if held_out_rows
        else None
    )

    return {
        **base,
        "real_whatsapp_fpr": _group_fpr("real_whatsapp"),
        "real_filtered_fpr": _group_fpr("real_filtered"),
        "held_out_generator": held_label,
        "held_out_recall": held_recall,
    }


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall metrics, confusion matrix, per-generator recall, per-group FPR, audio & video breakdowns."""
    if not records:
        return {"count": 0, "error": "No labeled samples evaluated."}

    y_true = np.array([r["label"] for r in records], dtype=int)
    y_prob = np.array([r["pred_fake_prob"] for r in records], dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)

    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    ece = compute_ece(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    by_generator: dict[str, dict[str, Any]] = {}
    gens = sorted({r["generator"] for r in records if r["label"] == 1})
    real_subset = [r for r in records if r["label"] == 0]
    for gen in gens:
        fake_sub = [r for r in records if r["label"] == 1 and r["generator"] == gen]
        comb = real_subset + fake_sub
        gt = np.array([x["label"] for x in comb], dtype=int)
        gp = np.array([x["pred_fake_prob"] for x in comb], dtype=float)
        gpred = (gp >= 0.5).astype(int)
        recall = float(np.mean([x["pred_fake_prob"] >= 0.5 for x in fake_sub]))
        by_generator[gen] = {
            "fake_count": len(fake_sub),
            "recall": round(recall, 4),
            "detection_rate": round(recall, 4),
            "auc": round(float(roc_auc_score(gt, gp)), 4) if len(np.unique(gt)) > 1 else None,
            "f1": round(float(f1_score(gt, gpred, zero_division=0)), 4),
            "ece": round(compute_ece(gt, gp), 4),
        }

    # Per-group false-positive rate (e.g. real vs real_whatsapp vs real_filtered)
    by_real_group_fpr: dict[str, dict[str, Any]] = {}
    real_groups = sorted({r["generator"] for r in real_subset})
    for grp in real_groups:
        grp_rows = [r for r in real_subset if r["generator"] == grp]
        fp = sum(1 for r in grp_rows if r["pred_fake_prob"] >= 0.5)
        by_real_group_fpr[grp] = {
            "count": len(grp_rows),
            "false_positives": fp,
            "fpr": round(float(fp) / float(max(1, len(grp_rows))), 4),
        }

    # Audio breakdown: per-language (en/ta/hi) and per-compression flag
    audio_rows = [r for r in records if r.get("media") == "audio"]
    by_audio_language: dict[str, dict[str, Any]] = {}
    for lang in sorted({str(r.get("language") or "unknown") for r in audio_rows}):
        sub = [r for r in audio_rows if (r.get("language") or "unknown") == lang]
        by_audio_language[lang] = _binary_slice_metrics(sub)

    by_audio_compressed: dict[str, dict[str, Any]] = {}
    for flag in sorted({str(r.get("compressed", False)).lower() for r in audio_rows}):
        sub = [r for r in audio_rows if str(r.get("compressed", False)).lower() == flag]
        by_audio_compressed[flag] = _binary_slice_metrics(sub)

    # Video breakdown: per-tool metrics (physics_checker, lipsync, image_detector on frames, reconstruction)
    video_rows = [r for r in records if r.get("media") == "video"]
    by_video_tool: dict[str, dict[str, Any]] = {}
    for tool_name in ("physics_checker", "lipsync", "image_detector", "reconstruction", "voice_detector", "metadata"):
        score_key = f"tool_{tool_name}_score"
        app_key = f"tool_{tool_name}_applicable"
        app_rows = [r for r in video_rows if r.get(app_key)]
        if not app_rows:
            if video_rows:
                by_video_tool[tool_name] = {
                    "applicable_count": 0,
                    "mean_fake_score": None,
                    "auc": None,
                    "accuracy": None,
                    "f1": None,
                    "recall": None,
                    "fpr": None,
                }
            continue
        metrics = _binary_slice_metrics(app_rows, prob_key=score_key)
        metrics["applicable_count"] = len(app_rows)
        metrics["mean_fake_score"] = round(float(np.mean([float(r[score_key]) for r in app_rows])), 4)
        by_video_tool[tool_name] = metrics

    return {
        "count": len(records),
        "real_count": int(np.sum(y_true == 0)),
        "fake_count": int(np.sum(y_true == 1)),
        "auc": round(auc, 4) if auc is not None else None,
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "ece": round(ece, 4),
        "confusion_matrix": cm,
        "by_generator": by_generator,
        "by_real_group_fpr": by_real_group_fpr,
        "by_audio_language": by_audio_language,
        "by_audio_compressed": by_audio_compressed,
        "by_video_tool": by_video_tool,
        "samples": records,
    }


def _evaluate_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the end-to-end app pipeline (no UI) over a list of labeled items."""
    records: list[dict[str, Any]] = []
    for item in items:
        ctx = route_media(item["path"])
        analysis = run_detective_agent(ctx, language="en")
        tools_map = analysis.get("tools") or {}
        rec: dict[str, Any] = {
            "file": str(item["path"]),
            "label": int(item["label"]),
            "generator": item.get("generator", "unknown"),
            "media": item.get("media", ctx.media_type),
            "degraded": bool(item.get("degraded", False)),
            "split": item.get("split", "all"),
            "language": item.get("language") or analysis.get("speech_language") or "unknown",
            "codec": item.get("codec", "unknown"),
            "compressed": bool(item.get("compressed", False)),
            "verdict": analysis["verdict"],
            "pred_fake_prob": float(analysis["fused_fake_score"]),
            "confidence": float(analysis["confidence"]),
        }
        for tname in EVAL_TOOLS:
            tinfo = tools_map.get(tname) or {}
            rec[f"tool_{tname}_applicable"] = bool(tinfo.get("applicable", False))
            rec[f"tool_{tname}_score"] = float(
                tinfo.get("calibrated_fake_score", tinfo.get("fake_score", 0.5))
            )
            rec[f"tool_{tname}_conf"] = float(
                tinfo.get("calibrated_confidence", tinfo.get("confidence", 0.0))
            )
        records.append(rec)
    return compute_metrics(records)


def evaluate_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Run DeepProof-GenAI across a labeled dataset folder and return metrics."""
    items = discover_labeled_files(dataset_dir)
    return _evaluate_items(items)


def evaluate_manifest(
    manifest_path: Path,
    *,
    split: str = "test",
    media: str = "all",
) -> dict[str, Any]:
    """Run DeepProof-GenAI across a filtered manifest CSV and return metrics."""
    items = load_manifest_items(manifest_path, split=split, media=media)
    return _evaluate_items(items)


def _save_eval_artifacts(
    summary: dict[str, Any],
    *,
    eval_dir: Path,
    tag: str,
) -> dict[str, str]:
    """Save CSV tables and PNG evaluation plots to ``outputs/eval/``."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    samples = summary.get("samples") or []
    pred_csv = eval_dir / f"predictions_{tag}.csv"
    if samples:
        cols = list(samples[0].keys())
        with pred_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(samples)
    else:
        pred_csv.write_text("", encoding="utf-8")
    artifacts["predictions_csv"] = str(pred_csv)

    sum_csv = eval_dir / f"summary_{tag}.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "group", "count", "auc", "accuracy", "f1", "ece", "recall", "fpr"])
        w.writerow(
            [
                "overall",
                tag,
                summary.get("count", 0),
                summary.get("auc"),
                summary.get("accuracy"),
                summary.get("f1"),
                summary.get("ece"),
                "",
                "",
            ]
        )
        for gen, vals in (summary.get("by_generator") or {}).items():
            w.writerow(["generator_recall", gen, vals.get("fake_count"), vals.get("auc"), "", vals.get("f1"), vals.get("ece"), vals.get("recall"), ""])
        for grp, vals in (summary.get("by_real_group_fpr") or {}).items():
            w.writerow(["real_group_fpr", grp, vals.get("count"), "", "", "", "", "", vals.get("fpr")])
        for lang, vals in (summary.get("by_audio_language") or {}).items():
            w.writerow(["audio_language", lang, vals.get("count"), vals.get("auc"), vals.get("accuracy"), vals.get("f1"), vals.get("ece"), vals.get("recall"), vals.get("fpr")])
        for comp, vals in (summary.get("by_audio_compressed") or {}).items():
            w.writerow(["audio_compressed", comp, vals.get("count"), vals.get("auc"), vals.get("accuracy"), vals.get("f1"), vals.get("ece"), vals.get("recall"), vals.get("fpr")])
        for tname, vals in (summary.get("by_video_tool") or {}).items():
            w.writerow(["video_tool", tname, vals.get("applicable_count"), vals.get("auc"), vals.get("accuracy"), vals.get("f1"), vals.get("ece"), vals.get("recall"), vals.get("fpr")])
    artifacts["summary_csv"] = str(sum_csv)

    if not samples:
        return artifacts

    # 1. Confusion Matrix PNG
    cm = np.array(summary.get("confusion_matrix") or [[0, 0], [0, 0]], dtype=int)
    cm_png = eval_dir / f"confusion_matrix_{tag}.png"
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    try:
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Pred Real", "Pred Fake"])
        ax.set_yticks([0, 1], labels=["True Real", "True Fake"])
        ax.set_title(f"Confusion Matrix ({tag})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(str(cm_png), dpi=130)
        artifacts["confusion_matrix_png"] = str(cm_png)
    finally:
        plt.close(fig)

    # 2. Reliability / ECE Diagram PNG
    y_true = np.array([int(r["label"]) for r in samples], dtype=int)
    y_prob = np.array([float(r["pred_fake_prob"]) for r in samples], dtype=float)
    bins = np.linspace(0.0, 1.0, 11)
    bin_accs, bin_confs = [], []
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == 9 else y_prob < hi)
        if np.any(mask):
            bin_confs.append(float(np.mean(y_prob[mask])))
            bin_accs.append(float(np.mean(y_true[mask] == 1)))
    ece_png = eval_dir / f"reliability_{tag}.png"
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    try:
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect")
        if bin_confs:
            ax.plot(bin_confs, bin_accs, "o-", color="#2563eb", label=f"Model (ECE={summary.get('ece')})")
        ax.set_xlabel("Predicted Fake Probability")
        ax.set_ylabel("Empirical Fake Fraction")
        ax.set_title(f"Calibration Reliability ({tag})")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(str(ece_png), dpi=130)
        artifacts["reliability_png"] = str(ece_png)
    finally:
        plt.close(fig)

    # 3. Group breakdown bar PNG
    bar_labels: list[str] = []
    bar_vals: list[float] = []
    for gen, vals in (summary.get("by_generator") or {}).items():
        if vals.get("recall") is not None:
            bar_labels.append(f"Recall:{gen}")
            bar_vals.append(float(vals["recall"]))
    for grp, vals in (summary.get("by_real_group_fpr") or {}).items():
        if vals.get("fpr") is not None:
            bar_labels.append(f"FPR:{grp}")
            bar_vals.append(float(vals["fpr"]))
    if bar_labels:
        grp_png = eval_dir / f"group_metrics_{tag}.png"
        fig, ax = plt.subplots(figsize=(max(5.5, 1.2 * len(bar_labels)), 3.8))
        try:
            colors = ["#10b981" if lbl.startswith("Recall:") else "#ef4444" for lbl in bar_labels]
            ax.bar(bar_labels, bar_vals, color=colors, alpha=0.88)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Rate (0-1)")
            ax.set_title(f"Per-Generator Recall & Per-Group FPR ({tag})")
            ax.tick_params(axis="x", rotation=20)
            ax.grid(True, axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(str(grp_png), dpi=130)
            artifacts["group_metrics_png"] = str(grp_png)
        finally:
            plt.close(fig)

    return artifacts


def format_summary_tables(summary: dict[str, Any]) -> str:
    """Format readable CLI summary tables (overall, generator recall, real FPR, audio lang/comp, video tools)."""
    if not summary.get("count"):
        return json.dumps(summary, indent=2)

    lines = [
        f"=== Evaluation Summary (n={summary['count']}, real={summary['real_count']}, fake={summary['fake_count']}) ===",
        f"AUC: {summary.get('auc')} | Accuracy: {summary.get('accuracy')} | F1: {summary.get('f1')} | ECE: {summary.get('ece')}",
        f"Confusion Matrix [[TN, FP], [FN, TP]]: {summary.get('confusion_matrix')}",
    ]
    if summary.get("by_generator"):
        lines.append("\n-- Per-Generator Recall --")
        lines.append(f"{'Generator':<18} {'FakeN':>6} {'Recall':>8} {'AUC':>8} {'F1':>8} {'ECE':>8}")
        for gen, v in summary["by_generator"].items():
            lines.append(f"{gen:<18} {v['fake_count']:>6} {str(v['recall']):>8} {str(v['auc']):>8} {str(v['f1']):>8} {str(v['ece']):>8}")

    if summary.get("by_real_group_fpr"):
        lines.append("\n-- Per-Group False-Positive Rate (Real Subgroups) --")
        lines.append(f"{'Group':<18} {'Count':>6} {'FP':>6} {'FPR':>8}")
        for grp, v in summary["by_real_group_fpr"].items():
            lines.append(f"{grp:<18} {v['count']:>6} {v['false_positives']:>6} {v['fpr']:>8.4f}")

    if summary.get("by_audio_language"):
        lines.append("\n-- Audio Metrics Per Language --")
        lines.append(f"{'Language':<12} {'N':>5} {'AUC':>8} {'Acc':>8} {'F1':>8} {'ECE':>8} {'Recall':>8} {'FPR':>8}")
        for lang, v in summary["by_audio_language"].items():
            lines.append(
                f"{lang:<12} {v['count']:>5} {str(v['auc']):>8} {str(v['accuracy']):>8} "
                f"{str(v['f1']):>8} {str(v['ece']):>8} {str(v['recall']):>8} {str(v['fpr']):>8}"
            )

    if summary.get("by_audio_compressed"):
        lines.append("\n-- Audio Metrics Per Compression Flag --")
        lines.append(f"{'Compressed':<12} {'N':>5} {'AUC':>8} {'Acc':>8} {'F1':>8} {'ECE':>8} {'Recall':>8} {'FPR':>8}")
        for flag, v in summary["by_audio_compressed"].items():
            lines.append(
                f"{flag:<12} {v['count']:>5} {str(v['auc']):>8} {str(v['accuracy']):>8} "
                f"{str(v['f1']):>8} {str(v['ece']):>8} {str(v['recall']):>8} {str(v['fpr']):>8}"
            )

    if summary.get("by_video_tool"):
        lines.append("\n-- Video Metrics Per Tool --")
        lines.append(f"{'Tool':<18} {'AppN':>5} {'MeanScore':>10} {'AUC':>8} {'Acc':>8} {'F1':>8} {'Recall':>8} {'FPR':>8}")
        for tname, v in summary["by_video_tool"].items():
            lines.append(
                f"{tname:<18} {v['applicable_count']:>5} {str(v['mean_fake_score']):>10} "
                f"{str(v['auc']):>8} {str(v['accuracy']):>8} {str(v['f1']):>8} "
                f"{str(v['recall']):>8} {str(v['fpr']):>8}"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepProof-GenAI on labeled real/fake media.")
    parser.add_argument("dataset_dir", nargs="?", type=Path, default=None, help="Folder containing real/ and fake/ subfolders.")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest CSV generated by build_manifest.py.")
    parser.add_argument("--split", type=str, default="test", help="Manifest split to evaluate (default: test; or calib/all).")
    parser.add_argument(
        "--media",
        type=str,
        default="all",
        choices=("all", "image", "audio", "video"),
        help="Media filter when evaluating manifest (default: all).",
    )
    parser.add_argument("--eval-dir", type=Path, default=OUTPUTS_DIR / "eval", help="Output folder for CSV/PNG eval artifacts.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON metrics output path.")
    args = parser.parse_args()

    if args.manifest is not None:
        m_path = args.manifest if args.manifest.is_absolute() else (ROOT_DIR / args.manifest)
        summary = evaluate_manifest(m_path, split=args.split, media=args.media)
        tag = f"{args.media}_{args.split}"
    elif args.dataset_dir is not None:
        d_path = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT_DIR / args.dataset_dir)
        summary = evaluate_dataset(d_path)
        tag = "dataset"
    else:
        parser.error("Provide either dataset_dir or --manifest PATH.")
        return

    eval_dir = args.eval_dir if args.eval_dir.is_absolute() else (ROOT_DIR / args.eval_dir)
    artifacts = _save_eval_artifacts(summary, eval_dir=eval_dir, tag=tag)
    summary["artifacts"] = artifacts

    print(format_summary_tables(summary))
    print(f"\nSaved artifacts: {artifacts}")
    if args.out:
        out_path = args.out if args.out.is_absolute() else (ROOT_DIR / args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
