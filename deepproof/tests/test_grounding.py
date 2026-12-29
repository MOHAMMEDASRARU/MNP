"""Unit tests for core/grounding.py deterministic claim verification."""

from __future__ import annotations

from core.grounding import check_grounding


def _sample_tools() -> dict[str, dict]:
    return {
        "metadata": {
            "tool": "metadata",
            "applicable": True,
            "fake_score": 0.10,
            "confidence": 0.50,
            "evidence": ["EXIF camera metadata missing; C2PA marker absent."],
            "regions": [],
            "heatmap_path": None,
            "ood_score": None,
            "error": None,
        },
        "image_detector": {
            "tool": "image_detector",
            "applicable": True,
            "fake_score": 0.854,
            "confidence": 0.816,
            "evidence": [
                "Pretrained ViT/Swin detector synthetic score: 0.854.",
                "CLIP embedding distance to reference manifold (OOD score): 0.182.",
            ],
            "regions": [{"bbox": [10, 20, 110, 120], "score": 0.89}],
            "heatmap_path": "outputs/heatmaps/test.png",
            "ood_score": 0.182,
            "error": None,
        },
        "asr": {
            "tool": "asr",
            "applicable": True,
            "fake_score": 0.0,
            "confidence": 0.91,
            "evidence": [
                "ASR engine: faster-whisper-small",
                "Detected speech language: ta (probability=0.96)",
                "Transcript: Vanakkam",
                "[0.0s - 4.2s] Vanakkam",
            ],
            "regions": [],
            "heatmap_path": None,
            "ood_score": None,
            "error": None,
        },
        "factcheck": {
            "tool": "factcheck",
            "applicable": True,
            "fake_score": 0.35,
            "confidence": 0.55,
            "evidence": [
                "[SUPPORTED] Verified official announcement — (Sources: https://pib.gov.in/PressRelease.aspx?ID=123)"
            ],
            "regions": [],
            "heatmap_path": None,
            "ood_score": None,
            "error": None,
        },
    }


def test_grounding_accepts_rounded_numbers_timestamps_tools_languages_and_urls() -> None:
    tools = _sample_tools()
    findings = [
        "image_detector reported fake_score 0.85 (confidence 0.82, OOD 0.18).",
        "asr detected speech in Tamil from 0.0s to 4.20s (confidence 91%).",
        "factcheck verified https://pib.gov.in/PressRelease.aspx?ID=123 with metadata C2PA absent.",
    ]
    report = check_grounding(findings, tools)
    assert report["ok"] is True
    assert report["ungrounded"] == []


def test_grounding_flags_invented_number() -> None:
    tools = _sample_tools()
    report = check_grounding(
        ["image_detector found synthetic probability 0.99 across regions."],
        tools,
    )
    assert report["ok"] is False
    assert len(report["ungrounded"]) == 1
    assert "0.99" in report["ungrounded"][0]["items"]["numbers"]


def test_grounding_flags_invented_timestamp_tool_language_and_url() -> None:
    tools = _sample_tools()
    findings = [
        "asr transcribed speech at 14.8s in Hindi.",
        "voice_detector flagged synthetic speech on https://evil-clone.example.org/report.",
    ]
    report = check_grounding(findings, tools)
    assert report["ok"] is False
    assert len(report["ungrounded"]) == 2

    first = report["ungrounded"][0]["items"]
    assert "14.8s" in first["timestamps"]
    assert "hindi" in first["languages"]

    second = report["ungrounded"][1]["items"]
    assert "voice_detector" in second["tools"]
    assert "https://evil-clone.example.org/report" in second["urls"]


def test_grounding_rejects_unrounded_numeric_mismatch() -> None:
    tools = _sample_tools()
    # 0.854 rounds to 0.85, NOT 0.87
    report = check_grounding(["image_detector fake score was 0.87."], tools)
    assert report["ok"] is False
    assert "0.87" in report["ungrounded"][0]["items"]["numbers"]

