"""Background job execution and Server-Sent Events (SSE) progress streaming for FastAPI."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import OUTPUTS_DIR
from core.agent import run_detective_agent
from core.history import append_history
from core.report import generate_pdf_report
from core.router import route_media

logger = logging.getLogger("deepproof.api.jobs")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_outputs_url(path_str: str | None) -> str | None:
    """Convert a local file path inside ``OUTPUTS_DIR`` into a ``/outputs/...`` static URL."""
    if not path_str:
        return None
    try:
        rel = Path(path_str).resolve().relative_to(OUTPUTS_DIR.resolve())
        return f"/outputs/{rel.as_posix()}"
    except ValueError:
        return None


def _append_event(job: dict[str, Any], event_type: str, progress: float, message: str) -> None:
    cond: threading.Condition = job["cond"]
    with cond:
        job["progress"] = round(float(max(0.0, min(1.0, progress))), 4)
        job["message"] = str(message)
        job["updated_at"] = _now_utc()
        payload = {
            "event": event_type,
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "timestamp_utc": job["updated_at"],
        }
        job["events"].append(payload)
        cond.notify_all()


def _execute_job(job_id: str) -> None:
    """Run the exact same forensic pipeline functions used by app.py in a worker thread."""
    with _JOBS_LOCK:
        job = _JOBS[job_id]
    cond: threading.Condition = job["cond"]

    with cond:
        job["status"] = "running"
    _append_event(job, "progress", 0.05, "Detecting media type, hashing SHA-256, and extracting frames/audio...")

    def _progress_cb(frac: float, desc: str) -> None:
        _append_event(job, "progress", frac, desc)

    try:
        ctx = route_media(job["file_path"])
        analysis = run_detective_agent(
            ctx,
            language=job["language"],
            progress_cb=_progress_cb,
        )
        _append_event(job, "progress", 0.97, f"Generating {job['language'].upper()} PDF screening report...")
        pdf_path = generate_pdf_report(analysis, language=job["language"])
        append_history(analysis, pdf_path=pdf_path)

        enriched = dict(analysis)
        enriched["job_id"] = job_id
        enriched["pdf_path"] = pdf_path
        enriched["report_url"] = f"/api/jobs/{job_id}/report"
        enriched["heatmap_url"] = to_outputs_url(analysis.get("best_heatmap_path"))
        enriched["thumbnail_url"] = to_outputs_url(ctx.thumbnail_path)
        enriched["voice_timeline_url"] = to_outputs_url(analysis.get("voice_timeline_path"))
        enriched["trace_url"] = to_outputs_url(analysis.get("trace_path"))

        with cond:
            job["status"] = "completed"
            job["pdf_path"] = pdf_path
            job["result"] = enriched
        _append_event(job, "completed", 1.0, "Screening complete.")
    except Exception as exc:
        logger.exception("Background analysis job %s failed: %s", job_id, exc)
        with cond:
            job["status"] = "failed"
            job["error"] = f"{type(exc).__name__}: {exc}"
        _append_event(job, "failed", job["progress"], f"Analysis failed: {exc}")


def submit_analysis_job(file_path: Path, filename: str, language: str = "en") -> dict[str, Any]:
    """Queue a background forensic screening job and return its initial metadata."""
    job_id = uuid.uuid4().hex[:12]
    now = _now_utc()
    cond = threading.Condition()
    job_entry: dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "language": language,
        "filename": filename,
        "file_path": str(file_path),
        "created_at": now,
        "updated_at": now,
        "progress": 0.0,
        "message": "Queued for forensic screening.",
        "events": [
            {
                "event": "queued",
                "job_id": job_id,
                "status": "queued",
                "progress": 0.0,
                "message": "Queued for forensic screening.",
                "timestamp_utc": now,
            }
        ],
        "cond": cond,
        "result": None,
        "pdf_path": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job_entry

    worker = threading.Thread(
        target=_execute_job,
        args=(job_id,),
        name=f"deepproof-job-{job_id}",
        daemon=True,
    )
    worker.start()

    return {
        "job_id": job_id,
        "status": "queued",
        "language": language,
        "filename": filename,
        "events_url": f"/api/jobs/{job_id}/events",
        "result_url": f"/api/jobs/{job_id}",
        "report_url": f"/api/jobs/{job_id}/report",
    }


def get_job_snapshot(job_id: str) -> dict[str, Any] | None:
    """Return a JSON-safe snapshot of job state (or None if unknown)."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return None
    cond: threading.Condition = job["cond"]
    with cond:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "language": job["language"],
            "filename": job["filename"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "progress": job["progress"],
            "message": job["message"],
            "pdf_path": job["pdf_path"],
            "error": job["error"],
            "result": job["result"],
        }


def iter_job_sse_events(job_id: str) -> Iterator[str]:
    """Yield formatted SSE events for ``job_id`` until the job finishes."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return

    cond: threading.Condition = job["cond"]
    sent_idx = 0
    while True:
        with cond:
            events_len = len(job["events"])
            if sent_idx < events_len:
                batch = list(job["events"][sent_idx:])
                sent_idx = events_len
                done = job["status"] in {"completed", "failed"}
            elif job["status"] in {"completed", "failed"}:
                batch = []
                done = True
            else:
                notified = cond.wait(timeout=15.0)
                batch = []
                done = False
                if not notified and len(job["events"]) == sent_idx and job["status"] not in {"completed", "failed"}:
                    yield ": keepalive\n\n"
                    continue

        for ev in batch:
            yield f"event: {ev['event']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"

        if done and sent_idx >= len(job["events"]):
            break

