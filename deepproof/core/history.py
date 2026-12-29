"""History JSONL and user feedback CSV persistence helpers."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import FEEDBACK_CSV_PATH, HISTORY_PATH


def append_history(analysis: dict[str, Any], pdf_path: str | None = None) -> dict[str, Any]:
    """Append a completed case record to ``outputs/history.jsonl``."""
    case = analysis.get("case", {})
    record = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "case_id": case.get("case_id", ""),
        "filename": case.get("filename", ""),
        "media_type": case.get("media_type", ""),
        "sha256": case.get("sha256", ""),
        "verdict": analysis.get("verdict", "INCONCLUSIVE"),
        "confidence_pct": analysis.get("confidence_pct", 0.0),
        "language": analysis.get("language", "en"),
        "agent_mode": analysis.get("agent_mode", ""),
        "verification": analysis.get("verification", {}).get("summary_line", ""),
        "pdf_path": pdf_path or "",
        "warnings": analysis.get("warnings", []),
    }
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_history(limit: int = 100) -> list[dict[str, Any]]:
    """Read recent case records (newest first) from ``outputs/history.jsonl``."""
    if not HISTORY_PATH.exists():
        return []
    records: list[dict[str, Any]] = []
    with HISTORY_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    records.reverse()
    return records[:limit]


def log_feedback(
    *,
    case_id: str,
    verdict: str,
    confidence_pct: float,
    user_label: str,
    comment: str = "",
    csv_path: Path | None = None,
) -> Path:
    """Append a user feedback row ('Was this correct?') to ``outputs/feedback.csv``."""
    target = csv_path or FEEDBACK_CSV_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    write_header = not target.exists() or target.stat().st_size == 0
    with target.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(
                ["timestamp_utc", "case_id", "predicted_verdict", "confidence_pct", "user_feedback", "comment"]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                case_id,
                verdict,
                confidence_pct,
                user_label,
                comment.strip(),
            ]
        )
    return target

