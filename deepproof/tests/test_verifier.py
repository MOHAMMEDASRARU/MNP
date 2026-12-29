"""Unit tests for core/verifier.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.router import route_media
from core.verifier import mask_region_on_image, verify_suspicious_regions
from tools.base import make_tool_result


def test_mask_region_changes_pixels() -> None:
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[40:70, 40:70] = (255, 0, 0)
    masked = mask_region_on_image(img, [40, 40, 70, 70])
    assert masked.shape == img.shape
    assert int(masked[55, 55, 0]) < 150


def test_verifier_keeps_verified_and_drops_unsupported(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    tool_results = {
        "image_detector": make_tool_result(
            "image_detector",
            applicable=True,
            fake_score=0.85,
            confidence=0.85,
            evidence=["Initial image evidence"],
            regions=[
                {"bbox": [20, 20, 70, 70], "score": 0.90},   # Will be verified (big drop)
                {"bbox": [160, 160, 210, 210], "score": 0.65},  # Will be unsupported (tiny drop)
            ],
        )
    }

    def _mock_detector(arr: np.ndarray) -> dict:
        # If top-left box [20:70, 20:70] was altered/masked from original, score drops sharply
        orig_mean = float(arr[20:70, 20:70].mean())
        # Distinguish original vs masked top-left using a simple call counter or pixel diff
        if not hasattr(_mock_detector, "calls"):
            _mock_detector.calls = 0
        _mock_detector.calls += 1
        if _mock_detector.calls == 1:
            score = 0.85  # baseline
        elif _mock_detector.calls == 2:
            score = 0.45  # masked first region -> delta = 0.40 >= 0.05 (VERIFIED)
        else:
            score = 0.83  # masked second region -> delta = 0.02 < 0.05 (UNSUPPORTED)
        return make_tool_result("image_detector", applicable=True, fake_score=score, confidence=0.85)

    updated, summary = verify_suspicious_regions(
        ctx,
        tool_results,
        drop_threshold=0.05,
        detector_runners={"image_detector": _mock_detector},
    )

    assert summary["clues_checked"] == 2
    assert summary["clues_confirmed"] == 1
    assert summary["clues_discarded"] == 1
    assert summary["summary_line"] == "Clues checked: 2, confirmed: 1, discarded: 1"
    assert len(updated["image_detector"]["regions"]) == 1
    assert updated["image_detector"]["regions"][0]["bbox"] == [20, 20, 70, 70]

