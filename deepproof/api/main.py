"""FastAPI REST & SSE wrapper around the DeepProof-GenAI forensic screening pipeline."""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402,F401  # Bind workspace cache dirs before model imports
from api.jobs import get_job_snapshot, iter_job_sse_events, submit_analysis_job, to_outputs_url  # noqa: E402
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, HISTORY_PATH, OUTPUTS_DIR, SUPPORTED_LANGUAGES  # noqa: E402
from core.history import load_history, log_feedback  # noqa: E402
from core.report import generate_pdf_report  # noqa: E402
from core.router import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS  # noqa: E402
from tools.base import MODEL_CACHE  # noqa: E402

ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
ALLOWED_MIME_PREFIXES = ("image/", "video/", "audio/")
MAX_UPLOAD_MB = int(os.getenv("DEEPPROOF_MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_HISTORY_WRITE_LOCK = threading.Lock()


class FeedbackRequest(BaseModel):
    case_id: str
    user_label: str
    comment: str = ""
    verdict: str = ""
    confidence_pct: float = 0.0


app = FastAPI(title="DeepProof-GenAI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:7860",
        "http://127.0.0.1:7860",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _normalize_lang(lang: str) -> str:
    code = (lang or "en").strip().lower()
    if code not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language {lang!r}. Choose one of: {sorted(SUPPORTED_LANGUAGES.keys())}",
        )
    return code


def _validate_upload(file: UploadFile, data: bytes) -> str:
    raw_name = Path(file.filename or "upload.bin").name
    ext = Path(raw_name).suffix.lower()
    ctype = (file.content_type or "").lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )
    if ctype and not (ctype.startswith(ALLOWED_MIME_PREFIXES) or ctype == "application/octet-stream"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported Content-Type {ctype!r}; upload image, video, or audio.",
        )
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file ({len(data)} bytes) exceeds max limit of {MAX_UPLOAD_MB} MB.",
        )
    return raw_name


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service status, active agent engine mode, and loaded lazy models."""
    with MODEL_CACHE._lock:
        loaded = sorted(MODEL_CACHE._store.keys())
    engine_mode = f"claude-agent ({ANTHROPIC_MODEL})" if ANTHROPIC_API_KEY else "deterministic-fallback"
    return {
        "status": "ok",
        "service": "DeepProof-GenAI",
        "engine_mode": engine_mode,
        "anthropic_configured": bool(ANTHROPIC_API_KEY),
        "models_loaded": loaded,
    }


@app.post("/api/analyze", status_code=202)
async def analyze(
    file: UploadFile = File(...),
    lang: str = Form("en"),
    language: str | None = Form(None),
) -> dict[str, Any]:
    """Validate uploaded media, enqueue background screening job, and return ``job_id``."""
    chosen_lang = _normalize_lang(language if language is not None else lang)
    data = await file.read()
    safe_name = _validate_upload(file, data)

    upload_dir = OUTPUTS_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest.write_bytes(data)

    return submit_analysis_job(dest, safe_name, language=chosen_lang)


@app.get("/api/jobs/{job_id}/events")
def job_events(job_id: str) -> StreamingResponse:
    """Stream Server-Sent Events (SSE) progress updates for a running job."""
    snap = get_job_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return StreamingResponse(
        iter_job_sse_events(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    """Return job progress and final forensic screening result JSON."""
    snap = get_job_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return snap


@app.get("/api/jobs/{job_id}/report")
def job_report(job_id: str, lang: str | None = Query(None)) -> FileResponse:
    """Download the generated PDF screening report for a completed job."""
    snap = get_job_snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    if snap["status"] == "failed":
        raise HTTPException(status_code=500, detail=snap["error"] or "Job failed.")
    if snap["status"] != "completed" or not snap.get("result"):
        raise HTTPException(status_code=409, detail=f"Job {job_id} is still {snap['status']}.")

    result = snap["result"]
    target_lang = _normalize_lang(lang) if lang else result.get("language", "en")
    pdf_path = snap.get("pdf_path")
    if lang and target_lang != result.get("language"):
        pdf_path = generate_pdf_report(result, language=target_lang)
    elif not pdf_path or not Path(pdf_path).exists():
        pdf_path = generate_pdf_report(result, language=target_lang)

    return FileResponse(str(pdf_path), media_type="application/pdf", filename=Path(str(pdf_path)).name)


@app.get("/api/history")
def get_history(limit: int = Query(100, ge=1, le=500)) -> list[dict[str, Any]]:
    """Return recent persisted screening history entries."""
    items = load_history(limit=limit)
    for row in items:
        if row.get("pdf_path"):
            row["pdf_url"] = to_outputs_url(row["pdf_path"])
    return items


@app.delete("/api/history/{item_id}")
def delete_history_item(item_id: str) -> dict[str, Any]:
    """Delete a case record by ``case_id`` from ``outputs/history.jsonl``."""
    with _HISTORY_WRITE_LOCK:
        if not HISTORY_PATH.exists():
            raise HTTPException(status_code=404, detail=f"Case {item_id} not found in history.")
        kept: list[str] = []
        removed = 0
        with HISTORY_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    kept.append(raw)
                    continue
                if str(obj.get("case_id", "")) == item_id:
                    removed += 1
                else:
                    kept.append(raw)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Case {item_id} not found in history.")
        content = ("\n".join(kept) + "\n") if kept else ""
        HISTORY_PATH.write_text(content, encoding="utf-8")
    return {"deleted": item_id, "removed_count": removed}


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    """Record reviewer feedback to ``outputs/feedback.csv``."""
    verdict = payload.verdict
    conf_pct = payload.confidence_pct
    if not verdict:
        for row in load_history(limit=200):
            if str(row.get("case_id", "")) == payload.case_id:
                verdict = str(row.get("verdict", ""))
                conf_pct = float(row.get("confidence_pct", 0.0))
                break

    csv_path = log_feedback(
        case_id=payload.case_id,
        verdict=verdict,
        confidence_pct=conf_pct,
        user_label=payload.user_label,
        comment=payload.comment,
    )
    return {"status": "recorded", "case_id": payload.case_id, "csv_path": str(csv_path)}

