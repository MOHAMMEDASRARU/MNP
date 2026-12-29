"""Unit tests for core/calibration.py and core/fusion.py."""

from __future__ import annotations

from config import OOD_WARNING_TEXT
from core.calibration import calibrate_tool_outputs, temperature_scale_prob
from core.fusion import fuse_verdict
from tools.base import make_tool_result


def test_temperature_scaling_softens_extremes() -> None:
    raw = 0.95
    scaled = temperature_scale_prob(raw, 1.5)
    assert 0.5 < scaled < raw


def test_ood_reduces_confidence_and_adds_warning() -> None:
    tools = {
        "image_detector": make_tool_result(
            "image_detector", applicable=True, fake_score=0.90, confidence=0.88, ood_score=0.75
        ),
        "reconstruction": make_tool_result(
            "reconstruction", applicable=True, fake_score=0.82, confidence=0.80
        ),
    }
    cal_ood = calibrate_tool_outputs(tools)
    assert cal_ood["is_ood"] is True
    assert cal_ood["ood_penalty"] > 0.0
    assert OOD_WARNING_TEXT in cal_ood["warnings"]

    tools_in_dist = {
        "image_detector": make_tool_result(
            "image_detector", applicable=True, fake_score=0.90, confidence=0.88, ood_score=0.10
        ),
        "reconstruction": make_tool_result(
            "reconstruction", applicable=True, fake_score=0.82, confidence=0.80
        ),
    }
    cal_in = calibrate_tool_outputs(tools_in_dist)

    verdict_ood = fuse_verdict(cal_ood)
    verdict_in = fuse_verdict(cal_in)
    assert verdict_ood["confidence"] < verdict_in["confidence"]
    assert OOD_WARNING_TEXT in verdict_ood["warnings"]


def test_strong_disagreement_forces_inconclusive() -> None:
    tools = {
        "image_detector": make_tool_result(
            "image_detector", applicable=True, fake_score=0.92, confidence=0.90, ood_score=0.10
        ),
        "physics_checker": make_tool_result(
            "physics_checker", applicable=True, fake_score=0.12, confidence=0.85
        ),
    }
    cal = calibrate_tool_outputs(tools)
    assert len(cal["disagreements"]) >= 1

    fused = fuse_verdict(cal)
    assert fused["verdict"] == "INCONCLUSIVE"
    assert fused["confidence_pct"] <= 50.0
    assert len(fused["disagreements"]) >= 1


def test_consensus_real_and_fake_verdicts() -> None:
    fake_tools = {
        "image_detector": make_tool_result(
            "image_detector", applicable=True, fake_score=0.91, confidence=0.88, ood_score=0.12
        ),
        "reconstruction": make_tool_result(
            "reconstruction", applicable=True, fake_score=0.84, confidence=0.82
        ),
    }
    res_fake = fuse_verdict(calibrate_tool_outputs(fake_tools))
    assert res_fake["verdict"] == "LIKELY FAKE"

    real_tools = {
        "image_detector": make_tool_result(
            "image_detector", applicable=True, fake_score=0.12, confidence=0.88, ood_score=0.12
        ),
        "reconstruction": make_tool_result(
            "reconstruction", applicable=True, fake_score=0.18, confidence=0.82
        ),
    }
    res_real = fuse_verdict(calibrate_tool_outputs(real_tools))
    assert res_real["verdict"] == "REAL"

