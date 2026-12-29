"""Unit tests for scripts/verify_all.py PASS and FAIL behaviors."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.router import route_media
from scripts import verify_all


def test_format_table_and_nonzero_exit_on_failures() -> None:
    sample = [
        verify_all.CheckResult("1. Config", True, "OK"),
        verify_all.CheckResult("2. Agent", False, "Missing API key"),
    ]
    txt = verify_all.format_results_table(sample)
    assert "PASS" in txt and "FAIL" in txt and "1/2 PASSED, 1/2 FAILED" in txt

    with patch("scripts.verify_all.run_all_checks", return_value=sample):
        assert verify_all.main() == 1

    with patch("scripts.verify_all.run_all_checks", return_value=[sample[0]]):
        assert verify_all.main() == 0


def test_individual_checks_pass_with_mocked_env_and_artifacts(
    sample_image_path: Path, tmp_path: Path
) -> None:
    # Build mock project layout in tmp_path
    data_dir = tmp_path / "data"
    eval_dir = tmp_path / "outputs" / "eval"
    reports_dir = tmp_path / "outputs" / "reports"
    data_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)

    cal_file = data_dir / "calibration.json"
    cal_file.write_text(json.dumps({"num_samples": 120}), encoding="utf-8")
    (data_dir / "clip_probe.joblib").write_bytes(b"mock-probe")

    np.savez(
        data_dir / "reference_embeddings.npz",
        embeddings=np.ones((105, 512), dtype=np.float32),
        stats=np.array([0.85, 0.05], dtype=np.float32),
    )
    np.savez(
        data_dir / "voice_reference_embeddings.npz",
        embeddings=np.ones((105, 1024), dtype=np.float32),
        stats=np.array([0.82, 0.06], dtype=np.float32),
    )

    time.sleep(0.05)
    (eval_dir / "results.md").write_text("# Results", encoding="utf-8")
    (eval_dir / "ablation_table.csv").write_text("variant,auc\nfull,0.9\n", encoding="utf-8")
    (eval_dir / "robustness_curves.csv").write_text("perturbation,level\njpeg,95\n", encoding="utf-8")

    # 7 & 8 pass
    art_res = verify_all.check_artifacts(data_dir)
    eval_res = verify_all.check_eval_outputs(data_dir, eval_dir)
    assert art_res.passed is True, art_res.detail
    assert eval_res.passed is True, eval_res.detail

    # 1. Config passes with mocked 1-token API calls
    mock_client = MagicMock()
    mock_client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")]
    )
    with (
        patch.object(verify_all.config, "ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        cfg_res = verify_all.check_config()
    assert cfg_res.passed is True, cfg_res.detail

    # 2. Agent passes with claude-agent + existing trace + ok grounding
    trace_file = tmp_path / "trace.json"
    trace_file.write_text("{}", encoding="utf-8")
    fake_agent_out = {
        "agent_mode": "claude-agent (claude-sonnet-4-20250514)",
        "verdict": "REAL",
        "trace_path": str(trace_file),
        "grounding": {"ok": True, "ungrounded": []},
    }
    with (
        patch.object(verify_all.config, "ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("scripts.verify_all.route_media", return_value=route_media(sample_image_path)),
        patch("scripts.verify_all.run_detective_agent", return_value=fake_agent_out),
    ):
        ag_res = verify_all.check_agent_mode(sample_image_path)
    assert ag_res.passed is True, ag_res.detail

    # 4. Semantic inspector passes & logs token usage
    def _fake_sem(ctx):
        logging.getLogger("deepproof.tools.semantic_inspector").info(
            "Semantic inspector usage case=%s input_tokens=111 output_tokens=22", ctx.case_id
        )
        return {
            "tool": "semantic_inspector",
            "applicable": True,
            "fake_score": 0.1,
            "confidence": 0.28,
            "evidence": ["No issues"],
            "regions": [],
            "heatmap_path": None,
            "ood_score": None,
            "error": None,
        }

    with (
        patch.object(verify_all.config, "ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("scripts.verify_all.run_semantic_inspector", side_effect=_fake_sem),
    ):
        sem_res = verify_all.check_semantic_inspector(sample_image_path)
    assert sem_res.passed is True, sem_res.detail

    # 5. Fact-check passes with SUPPORTED / CONTRADICTED / UNVERIFIABLE
    mock_claims = [
        {"claim": "C1", "verdict": "SUPPORTED", "rationale": "ok", "sources": ["https://a.example"]},
        {"claim": "C2", "verdict": "CONTRADICTED", "rationale": "no", "sources": ["https://b.example"]},
        {"claim": "C3", "verdict": "UNVERIFIABLE", "rationale": "none", "sources": []},
    ]
    mock_fc_tool = {
        "tool": "factcheck",
        "applicable": True,
        "fake_score": 0.65,
        "confidence": 0.52,
        "evidence": ["ok"],
        "regions": [],
        "heatmap_path": None,
        "ood_score": None,
        "error": None,
    }
    with (
        patch.object(verify_all.config, "ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("scripts.verify_all.verify_transcript_claims", return_value=(mock_claims, [], mock_fc_tool)),
    ):
        fc_res = verify_all.check_factcheck()
    assert fc_res.passed is True, fc_res.detail

    # 6. Translation passes EN/TA/HI PDFs + PyMuPDF extraction + faithful=True
    ctx = route_media(sample_image_path)
    base_analysis = {
        "agent_mode": "claude-agent",
        "language": "en",
        "verdict": "REAL",
        "confidence": 0.72,
        "confidence_pct": 72.0,
        "fused_fake_score": 0.28,
        "warnings": [],
        "disagreements": [],
        "verification": {"clues_checked": 0, "clues_confirmed": 0, "clues_discarded": 0, "details": []},
        "tools": {},
        "case": ctx.to_dict(),
        "agent_output": {
            "verdict": "REAL",
            "confidence": 0.72,
            "key_findings": ["image_detector score 0.28"],
            "tools_used": [],
            "tools_skipped": [],
            "disagreements": [],
            "recommendations": ["Verify SHA-256"],
        },
    }
    with (
        patch.object(verify_all.config, "ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("scripts.verify_all.run_detective_agent", return_value=base_analysis),
        patch(
            "scripts.verify_all.localize_findings_and_recommendations",
            side_effect=[
                (["image_detector மதிப்பெண் 0.28"], ["SHA-256 சரிபார்க்கவும்"], True),
                (["image_detector स्कोर 0.28"], ["SHA-256 सत्यापित करें"], True),
            ],
        ),
    ):
        tr_res = verify_all.check_translation_pdfs(sample_image_path, reports_dir)
    assert tr_res.passed is True, tr_res.detail


def test_checks_fail_cleanly_on_bad_state(sample_image_path: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    eval_dir = tmp_path / "outputs" / "eval"
    data_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)

    # Seed embeddings (<=100 and missing stats) fail check 7, even when clip_probe is also missing
    (data_dir / "calibration.json").write_text("{}", encoding="utf-8")
    np.savez(data_dir / "reference_embeddings.npz", embeddings=np.ones((16, 512), dtype=np.float32))
    np.savez(data_dir / "voice_reference_embeddings.npz", embeddings=np.ones((3, 1024), dtype=np.float32))
    art_fail = verify_all.check_artifacts(data_dir)
    assert art_fail.passed is False
    assert "clip_probe.joblib" in art_fail.detail
    assert "count=16" in art_fail.detail
    assert "missing 'stats'" in art_fail.detail

    # Stale results.md (older than calibration.json) fails check 8
    (eval_dir / "results.md").write_text("# Old", encoding="utf-8")
    (eval_dir / "ablation_table.csv").write_text("", encoding="utf-8")
    (eval_dir / "robustness_curves.csv").write_text("", encoding="utf-8")
    old_ts = (data_dir / "calibration.json").stat().st_mtime - 60.0
    for p in eval_dir.iterdir():
        os.utime(p, (old_ts, old_ts))
    assert verify_all.check_eval_outputs(data_dir, eval_dir).passed is False

    # Missing API key fails Config and Agent
    with patch.object(verify_all.config, "ANTHROPIC_API_KEY", ""):
        assert verify_all.check_config().passed is False
        assert verify_all.check_agent_mode(sample_image_path).passed is False

