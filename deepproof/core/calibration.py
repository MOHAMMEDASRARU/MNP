"""Confidence temperature scaling, CLIP OOD penalty, and inter-detector disagreement checks."""

from __future__ import annotations

import math
from typing import Any

from config import (
    DETECTOR_TEMPERATURES,
    DISAGREEMENT_HIGH_FAKE,
    DISAGREEMENT_LOW_FAKE,
    DISAGREEMENT_MIN_CONF,
    OOD_MAX_PENALTY,
    OOD_THRESHOLD,
    OOD_WARNING_TEXT,
    TOOL_WEIGHTS,
)
from tools.base import clamp01


def temperature_scale_prob(prob: float, temperature: float) -> float:
    """Apply temperature scaling ``sigmoid(logit(prob) / T)`` to soften overconfident scores."""
    p = max(1e-4, min(1.0 - 1e-4, float(prob)))
    t = max(0.25, float(temperature))
    logit = math.log(p / (1.0 - p))
    scaled = 1.0 / (1.0 + math.exp(-logit / t))
    return clamp01(scaled)


def detect_disagreements(calibrated_tools: dict[str, dict[str, Any]]) -> list[str]:
    """Identify strong high-confidence contradictions across forensic detectors."""
    eligible: list[tuple[str, float, float]] = []
    for name, info in calibrated_tools.items():
        if not info.get("applicable"):
            continue
        if TOOL_WEIGHTS.get(name, 0.0) <= 0.0:
            continue
        conf = float(info.get("calibrated_confidence", info.get("confidence", 0.0)))
        score = float(info.get("calibrated_fake_score", info.get("fake_score", 0.5)))
        if conf >= DISAGREEMENT_MIN_CONF:
            eligible.append((name, score, conf))

    high_fake = [item for item in eligible if item[1] >= DISAGREEMENT_HIGH_FAKE]
    low_fake = [item for item in eligible if item[1] <= DISAGREEMENT_LOW_FAKE]

    disagreements: list[str] = []
    for fn, fs, fc in high_fake:
        for rn, rs, rc in low_fake:
            if fn == rn:
                continue
            disagreements.append(
                f"Strong disagreement: {fn} indicates likely fake (score={fs:.2f}, conf={fc:.2f}) "
                f"while {rn} indicates likely real (score={rs:.2f}, conf={rc:.2f})."
            )
    return disagreements


def calibrate_tool_outputs(
    tool_results: dict[str, dict[str, Any]],
    *,
    ood_threshold: float = OOD_THRESHOLD,
) -> dict[str, Any]:
    """Calibrate per-tool probabilities, compute OOD confidence penalty, and detect conflicts."""
    calibrated_tools: dict[str, dict[str, Any]] = {}
    ood_scores: list[float] = []

    for name, res in tool_results.items():
        entry = dict(res)
        if res.get("ood_score") is not None:
            ood_scores.append(float(res["ood_score"]))

        if res.get("applicable") and TOOL_WEIGHTS.get(name, 0.0) > 0.0:
            temp = DETECTOR_TEMPERATURES.get(name, 1.2)
            raw_fake = float(res.get("fake_score", 0.5))
            raw_conf = float(res.get("confidence", 0.0))
            cal_fake = temperature_scale_prob(raw_fake, temp)
            # Soften confidence slightly with temperature > 1
            cal_conf = clamp01(raw_conf / math.sqrt(max(1.0, temp)))
            entry["calibrated_fake_score"] = round(cal_fake, 4)
            entry["calibrated_confidence"] = round(cal_conf, 4)
        else:
            entry["calibrated_fake_score"] = round(float(res.get("fake_score", 0.0)), 4)
            entry["calibrated_confidence"] = round(float(res.get("confidence", 0.0)), 4)

        calibrated_tools[name] = entry

    max_ood = max(ood_scores) if ood_scores else None
    is_ood = bool(max_ood is not None and max_ood > ood_threshold)
    ood_penalty = 0.0
    warnings: list[str] = []

    if is_ood and max_ood is not None:
        excess = (max_ood - ood_threshold) / max(1e-6, 1.0 - ood_threshold)
        ood_penalty = round(min(OOD_MAX_PENALTY, 0.14 + 0.25 * excess), 4)
        warnings.append(OOD_WARNING_TEXT)

    disagreements = detect_disagreements(calibrated_tools)

    return {
        "tools": calibrated_tools,
        "max_ood_score": round(max_ood, 4) if max_ood is not None else None,
        "is_ood": is_ood,
        "ood_penalty": ood_penalty,
        "warnings": warnings,
        "disagreements": disagreements,
    }

