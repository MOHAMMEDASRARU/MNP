"""Unit tests for core/history.py, scripts/evaluate.py, and app.py wiring."""

from __future__ import annotations

import csv
from pathlib import Path

from fastapi.testclient import TestClient

import app as dp_app
from core.history import log_feedback
from scripts.evaluate import compute_metrics, discover_labeled_files


def test_feedback_csv_logging(tmp_path: Path) -> None:
    csv_file = tmp_path / "feedback.csv"
    log_feedback(
        case_id="DP-TEST-001",
        verdict="REAL",
        confidence_pct=78.5,
        user_label="correct",
        comment="Verified original camera photo",
        csv_path=csv_file,
    )
    assert csv_file.exists()
    with csv_file.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2
    assert rows[1][1] == "DP-TEST-001"
    assert rows[1][4] == "correct"


def test_evaluate_metrics_and_generator_split(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "fake" / "sdxl").mkdir(parents=True)
    (tmp_path / "fake" / "faceswap").mkdir(parents=True)
    (tmp_path / "real" / "r1.png").write_bytes(b"x")
    (tmp_path / "fake" / "sdxl" / "f1.png").write_bytes(b"x")
    (tmp_path / "fake" / "faceswap" / "f2.png").write_bytes(b"x")

    found = discover_labeled_files(tmp_path)
    assert len(found) == 3
    gens = {item["generator"] for item in found}
    assert gens == {"real", "sdxl", "faceswap"}

    metrics = compute_metrics(
        [
            {"label": 0, "generator": "real", "pred_fake_prob": 0.15},
            {"label": 1, "generator": "sdxl", "pred_fake_prob": 0.88},
            {"label": 1, "generator": "faceswap", "pred_fake_prob": 0.76},
        ]
    )
    assert metrics["auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert "sdxl" in metrics["by_generator"]
    assert "faceswap" in metrics["by_generator"]


def test_gradio_and_fastapi_health() -> None:
    demo = dp_app.build_app()
    assert demo is not None

    # Verify neutral idle state before any upload/analysis
    idle_badge = dp_app._render_idle_verdict_html()
    assert "Awaiting upload" in idle_badge
    assert "verdict-idle" in idle_badge
    assert "%" not in idle_badge
    for verdict_tok in ("REAL", "LIKELY FAKE", "INCONCLUSIVE"):
        assert verdict_tok not in idle_badge
    assert dp_app._format_confidence_bar_html(None, None) == ""

    # Verify clearing file resets to neutral idle state while setting a file skips reset
    cleared = dp_app._on_media_change(None)
    assert "Awaiting upload" in cleared[1]
    assert cleared[2]["visible"] is False
    assert cleared[2]["value"] == ""
    assert cleared[4]["visible"] is False
    assert cleared[11] == {}
    non_clear = dp_app._on_media_change("sample.png")
    assert len(non_clear) == 13

    fastapi_app = dp_app.create_fastapi_app()
    client = TestClient(fastapi_app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

