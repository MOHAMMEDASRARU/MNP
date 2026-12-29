"""Verdict fusion combining calibrated tool scores, verification results, OOD penalty, and conflicts."""

from __future__ import annotations

from typing import Any

import numpy as np

from config import (
    MIN_DECISION_CONFIDENCE,
    TOOL_WEIGHTS,
    VERDICT_FAKE_THRESHOLD,
    VERDICT_REAL_THRESHOLD,
)
from tools.base import clamp01


def fuse_verdict(
    calibration_report: dict[str, Any],
    verification_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine calibrated tool results into a safe final verdict (REAL / LIKELY FAKE / INCONCLUSIVE)."""
    cal_tools: dict[str, dict[str, Any]] = calibration_report["tools"]
    disagreements: list[str] = list(calibration_report.get("disagreements") or [])
    warnings: list[str] = list(calibration_report.get("warnings") or [])
    ood_penalty: float = float(calibration_report.get("ood_penalty") or 0.0)

    # Verification adjustment factor per visual tool
    verify_factor_by_tool: dict[str, float] = {}
    if verification_summary and verification_summary.get("details"):
        by_tool: dict[str, list[str]] = {}
        for d in verification_summary["details"]:
            by_tool.setdefault(d["tool"], []).append(d["status"])
        for tname, statuses in by_tool.items():
            verified = sum(1 for s in statuses if s == "VERIFIED")
            verify_factor_by_tool[tname] = 1.05 if verified > 0 else 0.70

    weighted_sum = 0.0
    weight_total = 0.0
    active_scores: list[float] = []
    active_confs: list[float] = []

    for name, info in cal_tools.items():
        if not info.get("applicable"):
            continue
        base_w = TOOL_WEIGHTS.get(name, 0.0)
        if base_w <= 0.0:
            continue
        cal_fake = float(info.get("calibrated_fake_score", 0.5))
        cal_conf = float(info.get("calibrated_confidence", 0.0))
        if cal_conf <= 0.0:
            continue
        v_fac = verify_factor_by_tool.get(name, 1.0)
        eff_w = base_w * cal_conf * v_fac
        weighted_sum += cal_fake * eff_w
        weight_total += eff_w
        active_scores.append(cal_fake)
        active_confs.append(cal_conf)

    if weight_total <= 0.0 or not active_scores:
        return {
            "verdict": "INCONCLUSIVE",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "fused_fake_score": 0.5,
            "disagreements": disagreements,
            "warnings": warnings + ["Insufficient applicable forensic signals to determine authenticity."],
            "reasons": ["No applicable forensic detectors returned actionable confidence scores."],
        }

    fused_fake = clamp01(weighted_sum / weight_total)
    score_std = float(np.std(active_scores)) if len(active_scores) > 1 else 0.0
    decisiveness = abs(fused_fake - 0.5) * 2.0
    consensus = clamp01(1.0 - score_std * 1.4)
    base_conf = float(np.mean(active_confs))
    raw_final_conf = clamp01(0.55 * base_conf + 0.25 * decisiveness + 0.20 * consensus)

    # Apply OOD confidence penalty
    cal_final_conf = clamp01(raw_final_conf * (1.0 - ood_penalty))

    # Enforce safety policy on disagreements and low-confidence ambiguity
    reasons: list[str] = []
    if disagreements:
        verdict = "INCONCLUSIVE"
        cal_final_conf = min(cal_final_conf, 0.48)
        reasons.append(
            f"Output marked INCONCLUSIVE because {len(disagreements)} strong inter-detector disagreement(s) occurred."
        )
    elif cal_final_conf < MIN_DECISION_CONFIDENCE:
        verdict = "INCONCLUSIVE"
        reasons.append(
            f"Calibrated confidence ({cal_final_conf * 100:.1f}%) is below the {MIN_DECISION_CONFIDENCE * 100:.0f}% decision floor."
        )
    elif fused_fake >= VERDICT_FAKE_THRESHOLD:
        verdict = "LIKELY FAKE"
        reasons.append(
            f"Aggregated calibrated synthetic-media score ({fused_fake:.2f}) exceeds the {VERDICT_FAKE_THRESHOLD:.2f} fake threshold."
        )
    elif fused_fake <= VERDICT_REAL_THRESHOLD:
        verdict = "REAL"
        reasons.append(
            f"Aggregated calibrated synthetic-media score ({fused_fake:.2f}) stays within the <= {VERDICT_REAL_THRESHOLD:.2f} authentic band."
        )
    else:
        verdict = "INCONCLUSIVE"
        reasons.append(
            f"Aggregated score ({fused_fake:.2f}) falls inside the uncertain band ({VERDICT_REAL_THRESHOLD:.2f}-{VERDICT_FAKE_THRESHOLD:.2f})."
        )

    if verification_summary and verification_summary.get("clues_checked", 0) > 0:
        reasons.append(verification_summary["summary_line"] + ".")

    if warnings:
        reasons.extend(warnings)

    return {
        "verdict": verdict,
        "confidence": round(cal_final_conf, 4),
        "confidence_pct": round(cal_final_conf * 100.0, 1),
        "fused_fake_score": round(fused_fake, 4),
        "disagreements": disagreements,
        "warnings": warnings,
        "reasons": reasons,
    }

