"""Fit per-tool temperature/Platt scaling and per-media logistic-regression fusion from calib split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DETECTOR_TEMPERATURES, OUTPUTS_DIR, TOOL_WEIGHTS  # noqa: E402
from core.calibration import temperature_scale_prob  # noqa: E402
from core.router import route_media  # noqa: E402
from scripts.evaluate import compute_ece, load_manifest_items  # noqa: E402
from tools.asr import extract_transcript_info, run_asr  # noqa: E402
from tools.base import safe_tool_run  # noqa: E402
from tools.factcheck import run_factcheck  # noqa: E402
from tools.image_detector import run_image_detector  # noqa: E402
from tools.lipsync import run_lipsync_check  # noqa: E402
from tools.metadata import run_metadata_check  # noqa: E402
from tools.physics_checker import run_physics_checker  # noqa: E402
from tools.reconstruction import run_reconstruction_test  # noqa: E402
from tools.voice_detector import run_voice_detector  # noqa: E402

CALIB_TOOLS_BY_MEDIA: dict[str, tuple[str, ...]] = {
    "image": ("metadata", "image_detector", "reconstruction", "physics_checker"),
    "audio": ("metadata", "voice_detector", "factcheck"),
    "video": ("metadata", "image_detector", "reconstruction", "physics_checker", "voice_detector", "lipsync", "factcheck"),
}

ALL_CALIB_TOOLS: tuple[str, ...] = (
    "metadata",
    "image_detector",
    "reconstruction",
    "physics_checker",
    "voice_detector",
    "lipsync",
    "factcheck",
)


def _run_tools_for_item(item: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run applicable forensic tools on a manifest item and return raw per-tool dicts."""
    ctx = route_media(item["path"])
    raw: dict[str, dict[str, Any]] = {}
    raw["metadata"] = safe_tool_run("metadata", run_metadata_check, ctx)

    if ctx.media_type in {"image", "video"}:
        raw["image_detector"] = safe_tool_run("image_detector", run_image_detector, ctx)
        raw["reconstruction"] = safe_tool_run("reconstruction", run_reconstruction_test, ctx)
        raw["physics_checker"] = safe_tool_run("physics_checker", run_physics_checker, ctx)

    if ctx.has_audio and ctx.audio_path:
        raw["asr"] = safe_tool_run("asr", run_asr, ctx)
        raw["voice_detector"] = safe_tool_run("voice_detector", run_voice_detector, ctx)
        transcript = (
            extract_transcript_info(raw["asr"])["transcript"]
            if raw["asr"].get("applicable")
            else ""
        )
        if transcript:
            raw["factcheck"] = safe_tool_run("factcheck", run_factcheck, transcript)
        if ctx.media_type == "video":
            face_ok = raw.get("physics_checker", {}).get("applicable", False)
            speech_ok = raw["asr"].get("applicable", False) or raw["voice_detector"].get("applicable", False)
            if face_ok and speech_ok:
                raw["lipsync"] = safe_tool_run("lipsync", run_lipsync_check, ctx)

    return raw


def collect_raw_scores(
    items: list[dict[str, Any]],
    raw_csv_path: Path,
    *,
    use_cache: bool = False,
) -> list[dict[str, Any]]:
    """Run all tools on ``items`` and cache raw per-tool scores to ``raw_csv_path``."""
    if use_cache and raw_csv_path.exists():
        rows: list[dict[str, Any]] = []
        with raw_csv_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                row_clean: dict[str, Any] = {
                    "path": r["path"],
                    "media": r["media"],
                    "label": int(r["label"]),
                    "generator": r["generator"],
                    "language": r.get("language", ""),
                    "compressed": r.get("compressed", "false") == "true",
                }
                for t in ALL_CALIB_TOOLS:
                    row_clean[f"{t}_applicable"] = r.get(f"{t}_applicable", "False") == "True"
                    row_clean[f"{t}_fake_score"] = float(r.get(f"{t}_fake_score", 0.5))
                    row_clean[f"{t}_confidence"] = float(r.get(f"{t}_confidence", 0.0))
                rows.append(row_clean)
        if rows:
            return rows

    rows = []
    for item in items:
        raw_tools = _run_tools_for_item(item)
        row: dict[str, Any] = {
            "path": str(item["path"]),
            "media": item.get("media", "unknown"),
            "label": int(item["label"]),
            "generator": item.get("generator", "unknown"),
            "language": item.get("language", ""),
            "compressed": bool(item.get("compressed", False)),
        }
        for t in ALL_CALIB_TOOLS:
            tinfo = raw_tools.get(t) or {}
            row[f"{t}_applicable"] = bool(tinfo.get("applicable", False))
            row[f"{t}_fake_score"] = round(float(tinfo.get("fake_score", 0.5)), 6)
            row[f"{t}_confidence"] = round(float(tinfo.get("confidence", 0.0)), 6)
        rows.append(row)

    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "media", "label", "generator", "language", "compressed"]
    for t in ALL_CALIB_TOOLS:
        fieldnames.extend([f"{t}_applicable", f"{t}_fake_score", f"{t}_confidence"])

    with raw_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    return rows


def fit_temperature_for_tool(
    probs: np.ndarray,
    labels: np.ndarray,
    default_temp: float,
) -> tuple[float, float, float]:
    """Fit 1-parameter temperature scaling (and Platt intercept) minimizing binary log loss."""
    if len(probs) < 4 or len(np.unique(labels)) < 2:
        return round(float(default_temp), 4), round(1.0 / max(0.25, float(default_temp)), 4), 0.0

    clipped = np.clip(probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped / (1.0 - clipped))

    def _nll(params: np.ndarray) -> float:
        temp = float(params[0])
        scaled_logits = logits / temp
        p = 1.0 / (1.0 + np.exp(-np.clip(scaled_logits, -30.0, 30.0)))
        return float(log_loss(labels, p, labels=[0, 1]))

    res = minimize(_nll, x0=np.array([float(default_temp)]), bounds=[(0.25, 5.0)], method="L-BFGS-B")
    best_temp = float(res.x[0]) if res.success else float(default_temp)
    return round(best_temp, 4), round(1.0 / best_temp, 4), 0.0


def fit_calibration_for_media(
    rows: list[dict[str, Any]],
    media_type: str,
) -> dict[str, Any]:
    """Fit per-tool temperatures and logistic-regression fusion weights/bias for one media type."""
    tool_list = CALIB_TOOLS_BY_MEDIA.get(media_type, ALL_CALIB_TOOLS)
    temperatures: dict[str, float] = {t: float(DETECTOR_TEMPERATURES.get(t, 1.2)) for t in tool_list}
    platt_params: dict[str, dict[str, float]] = {}

    for t in tool_list:
        sub = [r for r in rows if r.get(f"{t}_applicable")]
        if sub:
            p_arr = np.array([float(r[f"{t}_fake_score"]) for r in sub], dtype=float)
            y_arr = np.array([int(r["label"]) for r in sub], dtype=int)
            temp, slope, intercept = fit_temperature_for_tool(p_arr, y_arr, temperatures[t])
        else:
            temp = temperatures[t]
            slope, intercept = round(1.0 / temp, 4), 0.0
        temperatures[t] = temp
        platt_params[t] = {"a": slope, "b": intercept, "n_applicable": len(sub)}

    # Build logistic regression feature matrix: [calibrated_score_t, is_applicable_t] for each tool
    feat_names: list[str] = []
    for t in tool_list:
        feat_names.extend([t, f"{t}_missing"])

    X_rows: list[list[float]] = []
    y_list: list[int] = []
    raw_avg_probs: list[float] = []

    for r in rows:
        feats: list[float] = []
        active_raw: list[float] = []
        for t in tool_list:
            app = bool(r.get(f"{t}_applicable"))
            raw_s = float(r.get(f"{t}_fake_score", 0.5))
            if app:
                cal_s = temperature_scale_prob(raw_s, temperatures[t])
                active_raw.append(raw_s)
            else:
                cal_s = 0.5
            feats.append(cal_s)
            feats.append(0.0 if app else 1.0)
        X_rows.append(feats)
        y_list.append(int(r["label"]))
        raw_avg_probs.append(float(np.mean(active_raw)) if active_raw else 0.5)

    y_vec = np.array(y_list, dtype=int)
    X_mat = np.array(X_rows, dtype=float)
    raw_arr = np.array(raw_avg_probs, dtype=float)

    fusion_weights: dict[str, float] = {t: float(TOOL_WEIGHTS.get(t, 1.0)) for t in tool_list}
    missing_weights: dict[str, float] = {t: 0.0 for t in tool_list}
    bias = 0.0
    fitted = False

    if len(rows) >= 6 and len(np.unique(y_vec)) > 1:
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_mat, y_vec)
        coefs = clf.coef_[0]
        for idx, t in enumerate(tool_list):
            fusion_weights[t] = round(float(coefs[2 * idx]), 4)
            missing_weights[t] = round(float(coefs[2 * idx + 1]), 4)
        bias = round(float(clf.intercept_[0]), 4)
        after_arr = clf.predict_proba(X_mat)[:, 1]
        fitted = True
    else:
        after_arr = raw_arr

    val_metrics: dict[str, Any] = {
        "n_samples": len(rows),
        "fitted": fitted,
        "before_log_loss": round(float(log_loss(y_vec, np.clip(raw_arr, 1e-4, 1.0 - 1e-4), labels=[0, 1])), 4)
        if len(rows) > 0
        else None,
        "after_log_loss": round(float(log_loss(y_vec, np.clip(after_arr, 1e-4, 1.0 - 1e-4), labels=[0, 1])), 4)
        if len(rows) > 0
        else None,
        "before_ece": round(compute_ece(y_vec, raw_arr), 4) if len(rows) > 0 else None,
        "after_ece": round(compute_ece(y_vec, after_arr), 4) if len(rows) > 0 else None,
        "after_auc": round(float(roc_auc_score(y_vec, after_arr)), 4)
        if len(np.unique(y_vec)) > 1
        else None,
        "after_accuracy": round(float(accuracy_score(y_vec, (after_arr >= 0.5).astype(int))), 4)
        if len(rows) > 0
        else None,
    }

    return {
        "media_type": media_type,
        "fitted": fitted,
        "num_samples": len(rows),
        "temperatures": temperatures,
        "platt_params": platt_params,
        "fusion_weights": fusion_weights,
        "missing_weights": missing_weights,
        "bias": bias,
        "validation_metrics": val_metrics,
    }


def run_calibration(
    manifest_path: Path,
    *,
    split: str = "calib",
    media: str = "all",
    raw_csv_path: Path = OUTPUTS_DIR / "eval" / "raw_scores.csv",
    out_path: Path = ROOT_DIR / "data" / "calibration.json",
    use_cache: bool = False,
) -> dict[str, Any]:
    """Fit separate calibration per media type on ``split`` and persist ``data/calibration.json``."""
    items = load_manifest_items(manifest_path, split=split, media=media)
    rows = collect_raw_scores(items, raw_csv_path, use_cache=use_cache)

    by_media: dict[str, dict[str, Any]] = {}
    target_media = ("image", "audio", "video") if media == "all" else (media,)
    for m_type in target_media:
        m_rows = [r for r in rows if r.get("media") == m_type]
        by_media[m_type] = fit_calibration_for_media(m_rows, m_type)

    # Top-level summary fields for clean consumption across image/audio/video
    merged_temps = dict(DETECTOR_TEMPERATURES)
    for m_info in by_media.values():
        if m_info.get("fitted"):
            merged_temps.update(m_info.get("temperatures", {}))

    primary_media = "image" if "image" in by_media else next(iter(by_media), "image")
    payload = {
        "fit_date": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "num_samples": len(rows),
        "temperatures": merged_temps,
        "fusion_weights": by_media.get(primary_media, {}).get("fusion_weights", dict(TOOL_WEIGHTS)),
        "bias": by_media.get(primary_media, {}).get("bias", 0.0),
        "validation_metrics": {m: info["validation_metrics"] for m, info in by_media.items()},
        "by_media": by_media,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit per-tool temperatures and per-media logistic regression fusion on calib split."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT_DIR / "data" / "manifest.csv",
        help="Manifest CSV path (default: deepproof/data/manifest.csv).",
    )
    parser.add_argument("--split", type=str, default="calib", help="Split to fit calibration on (default: calib).")
    parser.add_argument(
        "--media",
        type=str,
        default="all",
        choices=("all", "image", "audio", "video"),
        help="Media subset to calibrate (default: all).",
    )
    parser.add_argument(
        "--raw-out",
        type=Path,
        default=OUTPUTS_DIR / "eval" / "raw_scores.csv",
        help="Cache CSV for raw per-tool scores.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "data" / "calibration.json",
        help="Output calibration JSON file path.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse cached outputs/eval/raw_scores.csv instead of re-running tools.",
    )
    args = parser.parse_args()

    m_path = args.manifest if args.manifest.is_absolute() else (ROOT_DIR / args.manifest)
    raw_path = args.raw_out if args.raw_out.is_absolute() else (ROOT_DIR / args.raw_out)
    out_path = args.out if args.out.is_absolute() else (ROOT_DIR / args.out)

    result = run_calibration(
        m_path,
        split=args.split,
        media=args.media,
        raw_csv_path=raw_path,
        out_path=out_path,
        use_cache=args.use_cache,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

