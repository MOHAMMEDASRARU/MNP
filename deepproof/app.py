"""DeepProof-GenAI: Gradio UI (single app.py entry point) and optional FastAPI factory."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import config  # Must precede gradio/huggingface_hub so HF_HOME and caches bind first
import gradio as gr
import pandas as pd

from config import (
    ANTHROPIC_API_KEY,
    DISCLAIMER_BANNER,
    OUTPUTS_DIR,
    SUPPORTED_LANGUAGES,
)
from core.agent import run_detective_agent
from core.history import append_history, load_history, log_feedback
from core.report import generate_pdf_report
from core.router import route_media

logger = logging.getLogger("deepproof.app")

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto !important; }
.disclaimer-banner {
    background: #fff7ed;
    border-left: 5px solid #ea580c;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 12px;
    color: #7c2d12;
    font-size: 0.95rem;
}
.verdict-badge {
    padding: 14px 18px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 1.08rem;
    text-align: center;
    margin-bottom: 8px;
}
.verdict-real { background: #ecfdf5; color: #065f46; border: 1.5px solid #10b981; }
.verdict-fake { background: #fef2f2; color: #991b1b; border: 1.5px solid #ef4444; }
.verdict-inconclusive { background: #fffbeb; color: #92400e; border: 1.5px solid #f59e0b; }
.verdict-idle { background: #f1f5f9; color: #475569; border: 1.5px solid #cbd5e1; }
@media (max-width: 768px) {
    .verdict-badge { font-size: 0.98rem; padding: 10px 12px; }
}
"""

_IDLE_PROGRESS_TEXT = "Ready. Upload a file to begin forensic screening."
_IDLE_EXPLANATION_TEXT = "Findings, self-verification summary, and cautions will appear here."
_IDLE_TRANSCRIPT_TEXT = "_Run analysis on audio or video to view detected speech language and transcript._"
_IDLE_SCAM_TEXT = "_No speech scam-pattern warnings._"


def _empty_factcheck_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["Claim", "Status", "Sources", "Reason"])


def _render_idle_verdict_html() -> str:
    return '<div class="verdict-badge verdict-idle">Awaiting upload</div>'


def _render_verdict_html(verdict: str, confidence_pct: float) -> str:
    cls = "verdict-inconclusive"
    if verdict == "REAL":
        cls = "verdict-real"
    elif verdict == "LIKELY FAKE":
        cls = "verdict-fake"
    return (
        f'<div class="verdict-badge {cls}">'
        f"{verdict} &mdash; Calibrated Confidence: {confidence_pct:.1f}%"
        f"</div>"
    )


def _format_confidence_bar_html(confidence_pct: float | None, verdict: str | None) -> str:
    if confidence_pct is None or verdict is None:
        return ""
    pct = max(0.0, min(100.0, float(confidence_pct)))
    bar_color = "#f59e0b"
    if verdict == "REAL":
        bar_color = "#10b981"
    elif verdict == "LIKELY FAKE":
        bar_color = "#ef4444"
    return (
        '<div style="margin: 6px 0 12px 0;">'
        '<div style="font-size:0.85rem; color:#475569; margin-bottom:4px;">'
        f"Calibrated Confidence: <strong>{pct:.1f}%</strong>"
        "</div>"
        '<div style="width:100%; background:#e2e8f0; border-radius:999px; height:12px; overflow:hidden;">'
        f'<div style="width:{pct:.1f}%; background:{bar_color}; height:100%; transition:width 0.3s ease;"></div>'
        "</div></div>"
    )


def reset_results_panel() -> tuple[Any, ...]:
    """Return all result-panel components reset to their neutral pre-upload state."""
    return (
        _IDLE_PROGRESS_TEXT,
        _render_idle_verdict_html(),
        gr.update(value="", visible=False),
        None,
        gr.update(value=None, visible=False),
        _IDLE_EXPLANATION_TEXT,
        _IDLE_TRANSCRIPT_TEXT,
        _IDLE_SCAM_TEXT,
        _empty_factcheck_df(),
        None,
        None,
        {},
        "",
    )


def _on_media_change(file_path: str | None) -> tuple[Any, ...]:
    """Reset the result panel when the uploaded file is cleared."""
    if not file_path:
        return reset_results_panel()
    return (gr.skip(),) * 13


def _format_explanation_markdown(analysis: dict[str, Any]) -> str:
    case = analysis.get("case", {})
    out = analysis.get("agent_output", {})
    verif = analysis.get("verification", {})

    lines = [
        f"**Case ID:** `{case.get('case_id', '')}` | **Media:** `{case.get('media_type', '')}` "
        f"| **Mode:** `{analysis.get('agent_mode', '')}` | **SHA-256:** `{str(case.get('sha256', ''))[:16]}...`",
        "",
    ]
    if case.get("warnings"):
        for w in case["warnings"]:
            lines.append(f"> **Notice:** {w}")
        lines.append("")

    if analysis.get("warnings"):
        for w in analysis["warnings"]:
            lines.append(f"> **Warning:** {w}")
        lines.append("")

    lines.append("### Key Findings")
    for item in out.get("key_findings", []):
        lines.append(f"- {item}")

    if verif.get("clues_checked", 0) > 0:
        lines.extend(["", f"### Self-Verification: `{verif.get('summary_line', '')}`"])
        for d in verif.get("details", []):
            lines.append(
                f"- `{d['tool']}` bbox `{d['bbox']}`: "
                f"{d['baseline_score']:.2f} &rarr; {d['masked_score']:.2f} "
                f"(drop `{d['delta']:+.2f}`) &rarr; **{d['status']}**"
            )

    if analysis.get("disagreements"):
        lines.extend(["", "### Detector Disagreements"])
        for d in analysis["disagreements"]:
            lines.append(f"- {d}")

    if out.get("tools_skipped"):
        lines.extend(["", "### Skipped Tools"])
        for s in out["tools_skipped"]:
            lines.append(f"- `{s['tool']}`: {s['reason']}")

    if out.get("recommendations"):
        lines.extend(["", "### Recommendations"])
        for r in out["recommendations"]:
            lines.append(f"- {r}")

    return "\n".join(lines)


def _format_transcript_markdown(analysis: dict[str, Any]) -> str:
    transcript = str(analysis.get("transcript") or "").strip()
    segments = analysis.get("speech_segments") or []
    asr_conf = float(analysis.get("asr_confidence") or 0.0)
    if not transcript:
        return "_No speech transcript detected for this file._"

    lines: list[str] = []
    if analysis.get("speech_language"):
        lines.append(
            f"**Detected Speech Language:** `{analysis['speech_language']}` "
            f"(ASR confidence: `{asr_conf:.2f}`)"
        )
    lines.extend(["", "**Transcript:**", "", f"> {transcript}"])
    if segments:
        lines.extend(["", "**Timestamps:**"])
        for seg in segments[:10]:
            lines.append(f"- `{seg['start']} - {seg['end']}`: {seg['text']}")
    return "\n".join(lines)


def _format_scam_warnings_markdown(analysis: dict[str, Any]) -> str:
    scams = analysis.get("scam_patterns") or []
    if not scams:
        return "_No scam-pattern indicators detected in speech transcript._"
    lines = ["### Scam-Pattern Warnings"]
    for sc in scams:
        lines.append(f"- **{sc['category']}**: {sc['warning']}")
    return "\n".join(lines)


def _format_factcheck_dataframe(analysis: dict[str, Any]) -> pd.DataFrame:
    claims = analysis.get("factcheck_claims") or []
    if not claims:
        fc_tool = analysis.get("tools", {}).get("factcheck", {})
        if fc_tool and not fc_tool.get("applicable") and fc_tool.get("evidence"):
            return pd.DataFrame(
                [
                    {
                        "Claim": "(Claim checking skipped)",
                        "Status": "SKIPPED",
                        "Sources": "-",
                        "Reason": fc_tool["evidence"][0],
                    }
                ]
            )
        return _empty_factcheck_df()
    rows = [
        {
            "Claim": c.get("claim", ""),
            "Status": c.get("verdict", "UNVERIFIABLE"),
            "Sources": ", ".join(c.get("sources", [])[:3]) or "None",
            "Reason": c.get("rationale", ""),
        }
        for c in claims
    ]
    return pd.DataFrame(rows)


def _history_dataframe() -> pd.DataFrame:
    rows = load_history(limit=100)
    if not rows:
        return pd.DataFrame(
            columns=["Timestamp (UTC)", "Case ID", "Filename", "Media", "Verdict", "Confidence %", "Language", "PDF"]
        )
    formatted = [
        {
            "Timestamp (UTC)": r.get("timestamp_utc", ""),
            "Case ID": r.get("case_id", ""),
            "Filename": r.get("filename", ""),
            "Media": r.get("media_type", ""),
            "Verdict": r.get("verdict", ""),
            "Confidence %": r.get("confidence_pct", 0.0),
            "Language": r.get("language", "en"),
            "PDF": r.get("pdf_path", ""),
        }
        for r in rows
    ]
    return pd.DataFrame(formatted)


def run_full_analysis_ui(
    file_path: str | None,
    language: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> tuple[Any, ...]:
    """Run full DeepProof-GenAI pipeline from uploaded file to multilingual PDF report."""
    if not file_path:
        raise gr.Error("Please upload an image, video, or audio file before analyzing.")

    def _progress_cb(frac: float, desc: str) -> None:
        progress(frac, desc=desc)

    try:
        _progress_cb(0.05, "Detecting media type, hashing SHA-256, and extracting frames/audio...")
        ctx = route_media(file_path)

        analysis = run_detective_agent(ctx, language=language, progress_cb=_progress_cb)

        _progress_cb(0.97, f"Generating {language.upper()} PDF screening report...")
        pdf_path = generate_pdf_report(analysis, language=language)
        append_history(analysis, pdf_path=pdf_path)

        verdict = analysis["verdict"]
        conf_pct = float(analysis["confidence_pct"])

        slider_val = None
        orig_vis = ctx.analysis_image_path or ctx.thumbnail_path
        heat_vis = analysis.get("best_heatmap_path")
        if orig_vis and heat_vis and Path(orig_vis).exists() and Path(heat_vis).exists():
            slider_val = (orig_vis, heat_vis)

        voice_plot = analysis.get("voice_timeline_path")
        has_voice_plot = bool(voice_plot and Path(voice_plot).exists())

        state_payload = {
            "case_id": ctx.case_id,
            "verdict": verdict,
            "confidence_pct": conf_pct,
        }
        _progress_cb(1.0, "Screening complete.")

        return (
            f"Completed screening for **{ctx.filename}** (`{ctx.case_id}`).",
            _render_verdict_html(verdict, conf_pct),
            gr.update(value=_format_confidence_bar_html(conf_pct, verdict), visible=True),
            slider_val,
            gr.update(value=voice_plot if has_voice_plot else None, visible=has_voice_plot),
            _format_explanation_markdown(analysis),
            _format_transcript_markdown(analysis),
            _format_scam_warnings_markdown(analysis),
            _format_factcheck_dataframe(analysis),
            json.dumps(analysis.get("tools", {}), indent=2, ensure_ascii=False),
            pdf_path,
            state_payload,
            _history_dataframe(),
            "Feedback not submitted yet.",
        )
    except gr.Error:
        raise
    except Exception as exc:
        logger.exception("Analysis failed for %s: %s", file_path, exc)
        raise gr.Error(f"Could not analyze media file: {exc}")


def submit_feedback(
    user_label: str, comment: str, state_payload: dict[str, Any] | None
) -> str:
    """Record user feedback to outputs/feedback.csv."""
    if not state_payload or not state_payload.get("case_id"):
        return "Run an analysis first before submitting feedback."
    path = log_feedback(
        case_id=str(state_payload["case_id"]),
        verdict=str(state_payload.get("verdict", "")),
        confidence_pct=float(state_payload.get("confidence_pct", 0.0)),
        user_label=user_label,
        comment=comment or "",
    )
    return f"Thank you! Recorded '{user_label}' for case `{state_payload['case_id']}` in `{path.name}`."


def build_app() -> gr.Blocks:
    """Build the complete DeepProof-GenAI Gradio application."""
    llm_status = (
        "Claude Tool-Calling Agent Enabled"
        if ANTHROPIC_API_KEY
        else "Deterministic No-LLM Fallback Mode (set ANTHROPIC_API_KEY for Claude agent)"
    )

    with gr.Blocks(title="DeepProof-GenAI | Explainable Deepfake Screening") as demo:
        state = gr.State(value={})

        gr.Markdown(f"# DeepProof-GenAI — Explainable Multilingual Deepfake Screening\n*Engine status: {llm_status}*")
        gr.HTML(f'<div class="disclaimer-banner">{DISCLAIMER_BANNER}</div>')

        with gr.Tabs():
            with gr.Tab("Analyze"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=280):
                        media_input = gr.File(
                            label="Upload Image, Video, or Audio (max 60s analyzed)",
                            type="filepath",
                            file_types=["image", "video", "audio"],
                        )
                        lang_dropdown = gr.Dropdown(
                            label="Report & Findings Language",
                            choices=[(name, code) for code, name in SUPPORTED_LANGUAGES.items()],
                            value="en",
                        )
                        run_btn = gr.Button("Analyze Media", variant="primary")
                        progress_box = gr.Markdown(_IDLE_PROGRESS_TEXT)

                        with gr.Group():
                            gr.Markdown("#### Was this screening result helpful / accurate?")
                            feedback_comment = gr.Textbox(
                                label="Optional reviewer note",
                                placeholder="e.g., Original camera photo, AI meme, voice clone...",
                                lines=2,
                            )
                            with gr.Row():
                                fb_yes_btn = gr.Button("Yes — Correct", size="sm")
                                fb_no_btn = gr.Button("No — Incorrect", size="sm")
                            fb_status = gr.Markdown("")

                    with gr.Column(scale=2, min_width=340):
                        verdict_html = gr.HTML(_render_idle_verdict_html())
                        conf_bar_html = gr.HTML(value="", visible=False)
                        heatmap_slider = gr.ImageSlider(
                            label="Original vs. Forensic Heatmap Overlay (Drag Slider)",
                            type="filepath",
                            slider_position=50,
                        )
                        voice_timeline_img = gr.Image(
                            label="Voice-Clone Score Timeline & Waveform",
                            type="filepath",
                            visible=False,
                        )
                        pdf_download = gr.File(label="Download Multilingual PDF Screening Report")
                        explanation_md = gr.Markdown(_IDLE_EXPLANATION_TEXT)

                        with gr.Accordion("Speech Transcript, Scam Warnings & Fact-Check Results", open=True):
                            transcript_md = gr.Markdown(_IDLE_TRANSCRIPT_TEXT)
                            scam_warnings_md = gr.Markdown(_IDLE_SCAM_TEXT)
                            factcheck_table = gr.Dataframe(
                                value=_empty_factcheck_df,
                                label="Claim Fact-Check Results",
                                interactive=False,
                                wrap=True,
                            )

                        with gr.Accordion("Per-Tool Structured Forensic Output", open=False):
                            tool_json = gr.Code(language="json", label="Calibrated Tool Outputs")

            with gr.Tab("History"):
                gr.Markdown("### Past Screening Cases (`outputs/history.jsonl`)")
                refresh_hist_btn = gr.Button("Refresh History", size="sm")
                history_table = gr.Dataframe(
                    value=_history_dataframe,
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("About"):
                gr.Markdown(
                    "### About DeepProof-GenAI\n"
                    "DeepProof-GenAI combines specialized visual, acoustic, physical, metadata, speech, "
                    "and web fact-checking tools orchestrated by an agentic detective loop with:\n"
                    "1. **Self-Verification (Mask & Re-Test)**: Masks flagged image regions and drops unsupported clues.\n"
                    "2. **Confidence Calibration & OOD Guard**: Temperature-scales detector scores, checks CLIP manifold distance, "
                    "and emits `INCONCLUSIVE` when detectors strongly disagree.\n"
                    "3. **Multilingual Reports (EN / TA / HI)**: Generates downloadable ReportLab PDF reports.\n\n"
                    "### Reporting Deepfake Abuse / Cybercrime (India)\n"
                    "- **Helpline:** Call **1930** (24x7)\n"
                    "- **Portal:** https://cybercrime.gov.in\n"
                    "- Always preserve the original unmodified file and SHA-256 hash.\n\n"
                    f"> {DISCLAIMER_BANNER}"
                )

        reset_outputs = [
            progress_box,
            verdict_html,
            conf_bar_html,
            heatmap_slider,
            voice_timeline_img,
            explanation_md,
            transcript_md,
            scam_warnings_md,
            factcheck_table,
            tool_json,
            pdf_download,
            state,
            fb_status,
        ]
        media_input.clear(
            fn=reset_results_panel,
            inputs=[],
            outputs=reset_outputs,
            api_name="clear",
        )
        media_input.change(
            fn=_on_media_change,
            inputs=[media_input],
            outputs=reset_outputs,
            api_visibility="private",
        )

        run_btn.click(
            fn=run_full_analysis_ui,
            inputs=[media_input, lang_dropdown],
            outputs=[
                progress_box,
                verdict_html,
                conf_bar_html,
                heatmap_slider,
                voice_timeline_img,
                explanation_md,
                transcript_md,
                scam_warnings_md,
                factcheck_table,
                tool_json,
                pdf_download,
                state,
                history_table,
                fb_status,
            ],
            api_name="analyze",
        )
        fb_yes_btn.click(
            fn=lambda c, s: submit_feedback("correct", c, s),
            inputs=[feedback_comment, state],
            outputs=[fb_status],
            api_name="feedback_correct",
        )
        fb_no_btn.click(
            fn=lambda c, s: submit_feedback("incorrect", c, s),
            inputs=[feedback_comment, state],
            outputs=[fb_status],
            api_name="feedback_incorrect",
        )
        refresh_hist_btn.click(fn=_history_dataframe, inputs=[], outputs=[history_table], api_name="refresh_history")

    return demo


def create_fastapi_app():
    """Optional FastAPI app exposing REST endpoints alongside the mounted Gradio UI."""
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import FileResponse

    api = FastAPI(title="DeepProof-GenAI API", version="1.0.0")

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "DeepProof-GenAI"}

    @api.get("/api/history")
    def api_history() -> list[dict[str, Any]]:
        return load_history(limit=100)

    @api.post("/api/analyze")
    async def api_analyze(
        file: UploadFile = File(...),
        language: str = Form("en"),
    ) -> dict[str, Any]:
        upload_dir = OUTPUTS_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / (file.filename or "upload.bin")
        dest.write_bytes(await file.read())
        ctx = route_media(dest)
        analysis = run_detective_agent(ctx, language=language)
        pdf_path = generate_pdf_report(analysis, language=language)
        append_history(analysis, pdf_path=pdf_path)
        analysis["pdf_path"] = pdf_path
        return analysis

    @api.get("/api/report/{case_id}")
    def api_get_report(case_id: str, language: str = "en"):
        pdf_file = OUTPUTS_DIR / "reports" / f"{case_id}_{language}.pdf"
        return FileResponse(str(pdf_file), media_type="application/pdf", filename=pdf_file.name)

    gradio_blocks = build_app()
    return gr.mount_gradio_app(api, gradio_blocks, path="/")


if __name__ == "__main__":
    app = build_app()
    host = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    app.launch(
        server_name=host,
        server_port=port,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        allowed_paths=[str(OUTPUTS_DIR)],
    )
