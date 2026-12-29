"""LLM Detective Agent (Anthropic Claude tool-calling loop + deterministic no-LLM fallback)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config import (
    AGENT_MAX_RETRIES,
    AGENT_MAX_TOOL_CALLS,
    AGENT_TIMEOUT_SEC,
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    ANTHROPIC_MODEL_FAST,
    OUTPUTS_DIR,
)
from core.calibration import calibrate_tool_outputs
from core.fusion import fuse_verdict
from core.grounding import check_grounding
from core.router import MediaContext
from core.verifier import verify_suspicious_regions
from tools.asr import extract_transcript_info, run_asr
from tools.base import safe_tool_run
from tools.factcheck import detect_scam_patterns, run_factcheck, verify_transcript_claims
from tools.image_detector import run_image_detector
from tools.lipsync import run_lipsync_check
from tools.metadata import run_metadata_check
from tools.physics_checker import run_physics_checker
from tools.reconstruction import run_reconstruction_test
from tools.semantic_inspector import run_semantic_inspector
from tools.voice_detector import extract_voice_timeline, run_voice_detector

logger = logging.getLogger("deepproof.core.agent")

ALL_TOOL_NAMES: tuple[str, ...] = (
    "metadata",
    "image_detector",
    "reconstruction",
    "physics_checker",
    "semantic_inspector",
    "asr",
    "voice_detector",
    "lipsync",
    "factcheck",
)

CLAUDE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "inspect_metadata",
        "description": "Inspect EXIF, PNG chunks, video/audio container tags, and C2PA Content Credentials markers.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "detect_image_forgery",
        "description": "Run pretrained ViT/CLIP deepfake classifier, Grad-CAM localization heatmap, and CLIP OOD distance check on image or video frames.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "test_vae_reconstruction",
        "description": "Run Stable Diffusion VAE reconstruction-error forensic test and error heatmap on image or video frames.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_facial_physics",
        "description": "Check lighting direction, eye specular catchlight consistency, and face boundary blending seams via MediaPipe/OpenCV.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "inspect_semantics",
        "description": (
            "Inspect image or up to 3 suspicious video frames via vision model for observable anomalies "
            "(text/signage, hands/fingers, lighting/shadows, reflections, accessories, background geometry, skin/hair). "
            "Weak subjective signal capped at 1 call per case."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "transcribe_audio",
        "description": "Transcribe spoken dialogue and detect speech language (supports English, Tamil, Hindi) using Whisper.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "detect_voice_spoof",
        "description": "Run Wav2Vec2-based synthetic voice clone / TTS spoof detector and vocoder acoustic checks on audio.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_lipsync",
        "description": "Measure mouth-aperture vs speech-energy cross-correlation. Only run on video when BOTH face and speech audio are present.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "factcheck_claims",
        "description": "Extract verifiable factual claims from a speech transcript and search the web for supporting or contradicting sources.",
        "input_schema": {
            "type": "object",
            "properties": {
                "transcript": {
                    "type": "string",
                    "description": "Speech transcript text returned by transcribe_audio.",
                }
            },
            "required": ["transcript"],
        },
    },
]

SYSTEM_PROMPT = """You are DeepProof-GenAI, a forensic screening detective evaluating uploaded media for signs of synthetic generation or manipulation.

CRITICAL GROUNDING RULES:
1. You NEVER see, hear, or inspect the raw media file directly. You MUST reason strictly over the structured JSON outputs returned by the forensic tools you invoke.
2. NEVER invent scores, bounding boxes, timestamps, transcript words, URLs, or evidence not explicitly present in tool outputs.
3. Choose tools intelligently based on media_type and early tool results:
   - Always call inspect_metadata first.
   - For image or video: run detect_image_forgery, test_vae_reconstruction, and check_facial_physics.
   - For audio or video with audio: run transcribe_audio and detect_voice_spoof.
   - Only run check_lipsync if media_type is "video" AND has_audio is true AND both a face (check_facial_physics) and speech (transcribe_audio / voice_detector) appear present.
   - Only run factcheck_claims if transcribe_audio returned a non-empty transcript with checkable claims.
4. Keep total tool calls <= 10.
5. inspect_semantics is a weak, subjective signal and must never alone produce LIKELY FAKE.
6. Note explicitly that DeepProof-GenAI is a probabilistic screening aid to guide human judgment, not final legal proof.

When finished gathering tool evidence, output ONLY strict valid JSON matching this schema (no markdown fences):
{
  "verdict": "REAL" | "LIKELY FAKE" | "INCONCLUSIVE",
  "confidence": <float 0.0 to 1.0>,
  "key_findings": ["plain-language finding grounded strictly in tool output", ...],
  "tools_used": ["tool_name", ...],
  "tools_skipped": [{"tool": "tool_name", "reason": "why skipped"}],
  "disagreements": ["explicit conflict description if tools disagree"],
  "recommendations": ["practical next step for human reviewer"]
}"""


def validate_agent_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize strict agent output schema."""
    if not isinstance(payload, dict):
        raise ValueError("Agent output must be a JSON object.")

    verdict = str(payload.get("verdict", "INCONCLUSIVE")).upper().strip()
    if verdict not in {"REAL", "LIKELY FAKE", "INCONCLUSIVE"}:
        raise ValueError(f"Invalid verdict: {verdict!r}")

    conf = float(payload.get("confidence", 0.0))
    if conf > 1.0 and conf <= 100.0:
        conf = conf / 100.0
    conf = max(0.0, min(1.0, conf))

    key_findings = [str(x).strip() for x in (payload.get("key_findings") or []) if str(x).strip()]
    tools_used = [str(x).strip() for x in (payload.get("tools_used") or []) if str(x).strip()]
    raw_skipped = payload.get("tools_skipped") or []
    tools_skipped: list[dict[str, str]] = []
    for item in raw_skipped:
        if isinstance(item, dict) and item.get("tool"):
            tools_skipped.append(
                {"tool": str(item["tool"]), "reason": str(item.get("reason", "Not applicable."))}
            )
    disagreements = [str(x).strip() for x in (payload.get("disagreements") or []) if str(x).strip()]
    recommendations = [str(x).strip() for x in (payload.get("recommendations") or []) if str(x).strip()]

    return {
        "verdict": verdict,
        "confidence": round(conf, 4),
        "key_findings": key_findings,
        "tools_used": tools_used,
        "tools_skipped": tools_skipped,
        "disagreements": disagreements,
        "recommendations": recommendations,
    }


def _parse_json_from_text(raw_text: str) -> dict[str, Any]:
    """Extract and validate JSON object from model response text."""
    text = raw_text.strip()
    # Strip optional code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON object found in agent response.")
    parsed = json.loads(m.group(0))
    return validate_agent_json(parsed)


def _dispatch_tool(
    func_name: str,
    func_args: dict[str, Any],
    ctx: MediaContext,
    tool_results: dict[str, dict[str, Any]],
    factcheck_claims_holder: list[dict[str, Any]],
    scam_patterns_holder: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute one forensic tool by Anthropic function name and store under canonical tool key."""
    if func_name == "inspect_metadata":
        res = safe_tool_run("metadata", run_metadata_check, ctx)
        tool_results["metadata"] = res
        return res
    if func_name == "detect_image_forgery":
        res = safe_tool_run("image_detector", run_image_detector, ctx)
        tool_results["image_detector"] = res
        return res
    if func_name == "test_vae_reconstruction":
        res = safe_tool_run("reconstruction", run_reconstruction_test, ctx)
        tool_results["reconstruction"] = res
        return res
    if func_name == "check_facial_physics":
        res = safe_tool_run("physics_checker", run_physics_checker, ctx)
        tool_results["physics_checker"] = res
        return res
    if func_name == "inspect_semantics":
        res = safe_tool_run("semantic_inspector", run_semantic_inspector, ctx)
        tool_results["semantic_inspector"] = res
        return res
    if func_name == "transcribe_audio":
        res = safe_tool_run("asr", run_asr, ctx)
        tool_results["asr"] = res
        return res
    if func_name == "detect_voice_spoof":
        res = safe_tool_run("voice_detector", run_voice_detector, ctx)
        tool_results["voice_detector"] = res
        return res
    if func_name == "check_lipsync":
        res = safe_tool_run("lipsync", run_lipsync_check, ctx)
        tool_results["lipsync"] = res
        return res
    if func_name == "factcheck_claims":
        transcript = str(func_args.get("transcript", "")).strip()
        if not transcript and "asr" in tool_results:
            transcript = extract_transcript_info(tool_results["asr"])["transcript"]
        try:
            claims, scams, res = verify_transcript_claims(transcript)
            factcheck_claims_holder[:] = claims
            scam_patterns_holder[:] = scams
        except Exception:
            res = safe_tool_run("factcheck", run_factcheck, transcript)
            scam_patterns_holder[:] = detect_scam_patterns(transcript)
        tool_results["factcheck"] = res
        return res

    return {
        "tool": func_name,
        "applicable": False,
        "fake_score": 0.0,
        "confidence": 0.0,
        "evidence": [f"Unknown tool requested: {func_name}"],
        "regions": [],
        "heatmap_path": None,
        "ood_score": None,
        "error": f"Unknown tool: {func_name}",
    }


def _run_deterministic_plan(
    ctx: MediaContext,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Deterministic no-LLM fallback tool orchestration."""
    results: dict[str, dict[str, Any]] = {}
    claims_list: list[dict[str, Any]] = []
    scams_list: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    def _step(pct: float, desc: str) -> None:
        if progress_cb:
            progress_cb(pct, desc)

    _step(0.15, "Running metadata & C2PA inspection...")
    results["metadata"] = safe_tool_run("metadata", run_metadata_check, ctx)

    if ctx.media_type in {"image", "video"}:
        _step(0.28, "Running CLIP/ViT visual detector & Grad-CAM...")
        results["image_detector"] = safe_tool_run("image_detector", run_image_detector, ctx)

        _step(0.42, "Running Stable Diffusion VAE reconstruction test...")
        results["reconstruction"] = safe_tool_run("reconstruction", run_reconstruction_test, ctx)

        _step(0.55, "Checking facial lighting, eye catchlights & seam physics...")
        results["physics_checker"] = safe_tool_run("physics_checker", run_physics_checker, ctx)
        if not results["physics_checker"]["applicable"]:
            skipped.append(
                {
                    "tool": "physics_checker",
                    "reason": " ".join(results["physics_checker"]["evidence"]) or "No face detected.",
                }
            )
        skipped.append(
            {
                "tool": "semantic_inspector",
                "reason": "ANTHROPIC_API_KEY missing or disabled in deterministic fallback.",
            }
        )
    else:
        for t in ("image_detector", "reconstruction", "physics_checker", "semantic_inspector"):
            skipped.append({"tool": t, "reason": f"Not applicable to {ctx.media_type} media."})

    if ctx.has_audio and ctx.audio_path:
        _step(0.66, "Transcribing speech & detecting language (Whisper)...")
        results["asr"] = safe_tool_run("asr", run_asr, ctx)

        _step(0.75, "Running Wav2Vec2 voice-clone / spoof detector...")
        results["voice_detector"] = safe_tool_run("voice_detector", run_voice_detector, ctx)

        asr_info = extract_transcript_info(results["asr"]) if results["asr"]["applicable"] else {"transcript": ""}
        if asr_info["transcript"]:
            _step(0.82, "Checking scam patterns & factual claims...")
            try:
                claims_list, scams_list, fc_res = verify_transcript_claims(asr_info["transcript"])
            except Exception:
                fc_res = safe_tool_run("factcheck", run_factcheck, asr_info["transcript"])
                scams_list = detect_scam_patterns(asr_info["transcript"])
            results["factcheck"] = fc_res
            if not fc_res["applicable"]:
                skipped.append(
                    {"tool": "factcheck", "reason": " ".join(fc_res["evidence"]) or "Claim checking skipped."}
                )
        else:
            skipped.append({"tool": "factcheck", "reason": "No speech transcript available."})

        if ctx.media_type == "video":
            face_present = results.get("physics_checker", {}).get("applicable", False)
            speech_present = results["asr"]["applicable"] or results["voice_detector"]["applicable"]
            if face_present and speech_present:
                _step(0.88, "Checking audio-visual lip synchronization...")
                results["lipsync"] = safe_tool_run("lipsync", run_lipsync_check, ctx)
                if not results["lipsync"]["applicable"]:
                    skipped.append(
                        {"tool": "lipsync", "reason": " ".join(results["lipsync"]["evidence"])}
                    )
            else:
                skipped.append(
                    {
                        "tool": "lipsync",
                        "reason": "Requires both a trackable face and active speech in video.",
                    }
                )
        else:
            skipped.append({"tool": "lipsync", "reason": "Lip-sync applies only to video with audio."})
    else:
        for t in ("asr", "voice_detector", "factcheck", "lipsync"):
            skipped.append({"tool": t, "reason": "No audio track available."})

    return results, claims_list, scams_list, skipped


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert SDK response blocks, Paths, and NumPy scalars into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(item) for item in obj]
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _to_jsonable(obj.model_dump())
    if hasattr(obj, "item") and callable(obj.item):
        return _to_jsonable(obj.item())
    if hasattr(obj, "__dict__"):
        return {str(k): _to_jsonable(v) for k, v in vars(obj).items()}
    return str(obj)


def _build_cached_system_and_tools() -> tuple[Any, list[dict[str, Any]]]:
    """Attach Anthropic prompt cache breakpoints to system prompt and tools when SDK supports it."""
    try:
        import anthropic.types as anthropic_types

        supports_cache = hasattr(anthropic_types, "CacheControlEphemeralParam")
    except Exception:
        supports_cache = False

    if not supports_cache:
        return SYSTEM_PROMPT, CLAUDE_TOOL_SCHEMAS

    system_blocks = [
        {
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    tools_copy = [dict(tool) for tool in CLAUDE_TOOL_SCHEMAS]
    if tools_copy:
        tools_copy[-1]["cache_control"] = {"type": "ephemeral"}
    return system_blocks, tools_copy


def _call_correction_model(
    client: Any,
    *,
    messages: list[dict[str, Any]],
    system_param: Any,
    tools_param: list[dict[str, Any]],
) -> tuple[Any | None, dict[str, Any] | None, str]:
    """Run the single grounding correction turn using ANTHROPIC_MODEL_FAST with main-model fallback."""
    candidates: list[str] = []
    if ANTHROPIC_MODEL_FAST:
        candidates.append(ANTHROPIC_MODEL_FAST)
    if ANTHROPIC_MODEL not in candidates:
        candidates.append(ANTHROPIC_MODEL)

    last_exc: Exception | None = None
    for model_name in candidates:
        try:
            resp = client.messages.create(
                model=model_name,
                max_tokens=1200,
                temperature=0.0,
                system=system_param,
                tools=tools_param,
                messages=messages,
            )
            txt = "\n".join(blk.text for blk in resp.content if getattr(blk, "type", "") == "text")
            parsed = _parse_json_from_text(txt)
            return resp, parsed, model_name
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Grounding correction with %s failed (%s); %s",
                model_name,
                exc,
                "falling back to main model." if model_name != ANTHROPIC_MODEL else "no fallback left.",
            )
    if last_exc is not None:
        logger.warning("Grounding correction failed on all models (%s); dropping unsupported findings.", last_exc)
    return None, None, candidates[-1]


def _save_agent_trace(case_id: str, payload: dict[str, Any]) -> Path:
    """Persist full agent trace (messages, tool calls, results, grounding report) to JSON."""
    trace_path = OUTPUTS_DIR / "traces" / f"{case_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return trace_path


def _run_claude_agent_loop(
    ctx: MediaContext,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Run Anthropic Claude tool-calling loop capped at AGENT_MAX_TOOL_CALLS."""
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY, timeout=AGENT_TIMEOUT_SEC)
    system_param, tools_param = _build_cached_system_and_tools()
    tool_results: dict[str, dict[str, Any]] = {}
    claims_holder: list[dict[str, Any]] = []
    scams_holder: list[dict[str, Any]] = []
    tool_calls_log: list[dict[str, Any]] = []

    media_summary = {
        "case_id": ctx.case_id,
        "filename": ctx.filename,
        "media_type": ctx.media_type,
        "mime_type": ctx.mime_type,
        "width": ctx.width,
        "height": ctx.height,
        "duration_sec": ctx.duration_sec,
        "has_audio": ctx.has_audio,
        "num_sampled_frames": len(ctx.frame_paths),
        "warnings": ctx.warnings,
    }
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Analyze this ingested media context using the forensic tools and return your final "
                f"strict JSON screening assessment:\n{json.dumps(media_summary, indent=2)}"
            ),
        }
    ]

    calls_used = 0
    json_retried = False
    for turn in range(AGENT_MAX_TOOL_CALLS + 3):
        # Retry wrapper for transient API errors
        response = None
        last_exc: Exception | None = None
        for attempt in range(AGENT_MAX_RETRIES + 1):
            try:
                response = client.messages.create(
                    model=ANTHROPIC_MODEL,
                    max_tokens=1200,
                    temperature=0.0,
                    system=system_param,
                    tools=tools_param,
                    messages=messages,
                )
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("Anthropic API attempt %d failed: %s", attempt + 1, exc)
                if attempt < AGENT_MAX_RETRIES:
                    time.sleep(1.5 * (attempt + 1))

        if response is None:
            raise RuntimeError(f"Anthropic API failed after retries: {last_exc}")

        tool_uses = [blk for blk in response.content if getattr(blk, "type", "") == "tool_use"]
        text_blocks = [blk.text for blk in response.content if getattr(blk, "type", "") == "text"]

        if not tool_uses:
            raw_text = "\n".join(text_blocks)
            try:
                parsed = _parse_json_from_text(raw_text)
            except Exception as parse_exc:
                if json_retried:
                    raise
                json_retried = True
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was not valid schema-compliant JSON ({parse_exc}). "
                            "Return ONLY strict valid JSON matching the exact schema with keys: "
                            "verdict, confidence, key_findings, tools_used, tools_skipped, disagreements, recommendations."
                        ),
                    }
                )
                continue

            messages.append({"role": "assistant", "content": response.content})
            grounding_initial = check_grounding(parsed["key_findings"], tool_results)
            grounding_report: dict[str, Any] = {
                "ok": grounding_initial["ok"],
                "initial_ungrounded": grounding_initial["ungrounded"],
                "ungrounded": grounding_initial["ungrounded"],
                "retried": False,
                "correction_model": None,
                "dropped_count": 0,
                "dropped_findings": [],
            }

            if not grounding_initial["ok"]:
                issues_text = "\n".join(
                    f"- Finding #{item['index'] + 1} ({item['finding']!r}): {'; '.join(item['reasons'])}"
                    for item in grounding_initial["ungrounded"]
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Grounding check failed. The following key_findings mention items not present in tool outputs:\n"
                            f"{issues_text}\n\n"
                            "Return a corrected strict JSON object containing ONLY key_findings strictly supported by tool outputs."
                        ),
                    }
                )
                grounding_report["retried"] = True
                corr_resp, fixed_parsed, used_model = _call_correction_model(
                    client,
                    messages=messages,
                    system_param=system_param,
                    tools_param=tools_param,
                )
                grounding_report["correction_model"] = used_model
                if corr_resp is not None:
                    messages.append({"role": "assistant", "content": corr_resp.content})

                candidate = fixed_parsed if fixed_parsed is not None else parsed
                after_check = check_grounding(candidate["key_findings"], tool_results)
                grounding_report["ungrounded"] = after_check["ungrounded"]
                if not after_check["ok"]:
                    bad_indices = {item["index"] for item in after_check["ungrounded"]}
                    kept = [f for idx, f in enumerate(candidate["key_findings"]) if idx not in bad_indices]
                    dropped = [f for idx, f in enumerate(candidate["key_findings"]) if idx in bad_indices]
                    candidate["key_findings"] = kept
                    grounding_report["dropped_count"] = len(dropped)
                    grounding_report["dropped_findings"] = dropped
                    grounding_report["ok"] = False
                else:
                    grounding_report["ok"] = True
                parsed = candidate

            trace_meta = {
                "messages": messages,
                "tool_calls": tool_calls_log,
                "grounding_report": grounding_report,
            }
            return tool_results, claims_holder, scams_holder, parsed, trace_meta

        # Execute requested tool calls up to budget
        messages.append({"role": "assistant", "content": response.content})
        tool_result_blocks: list[dict[str, Any]] = []
        for tu in tool_uses:
            if calls_used >= AGENT_MAX_TOOL_CALLS:
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(
                            {
                                "applicable": False,
                                "error": "Tool call budget reached (max 10 calls). Produce final JSON now.",
                            }
                        ),
                    }
                )
                continue
            calls_used += 1
            if progress_cb:
                pct = min(0.85, 0.12 + 0.72 * (calls_used / float(AGENT_MAX_TOOL_CALLS)))
                progress_cb(pct, f"Agent running tool {calls_used}/{AGENT_MAX_TOOL_CALLS}: {tu.name}...")
            res = _dispatch_tool(
                tu.name, tu.input or {}, ctx, tool_results, claims_holder, scams_holder
            )
            tool_calls_log.append(
                {
                    "turn": turn + 1,
                    "id": getattr(tu, "id", ""),
                    "tool": tu.name,
                    "canonical_tool": res.get("tool", tu.name),
                    "input": tu.input or {},
                    "result": res,
                }
            )
            tool_result_blocks.append(
                {"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(res)}
            )
        messages.append({"role": "user", "content": tool_result_blocks})

    raise RuntimeError("Agent exceeded maximum turn budget without emitting final JSON.")


def _synthesize_fallback_findings(
    ctx: MediaContext,
    verified_tools: dict[str, dict[str, Any]],
    verification_summary: dict[str, Any],
    fusion_result: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Build grounded plain-language findings and recommendations strictly from tool outputs."""
    findings: list[str] = []
    for name in ALL_TOOL_NAMES:
        res = verified_tools.get(name)
        if not res or not res.get("applicable"):
            continue
        top_ev = " ".join(res.get("evidence", [])[:2])
        if name == "asr":
            findings.append(f"Speech transcription: {top_ev}")
        else:
            findings.append(
                f"{name}: fake_score={res['fake_score']:.2f}, confidence={res['confidence']:.2f} — {top_ev}"
            )

    if verification_summary.get("clues_checked", 0) > 0:
        findings.append(f"Region self-verification: {verification_summary['summary_line']}.")
    for w in fusion_result.get("warnings", []):
        findings.append(f"Caution: {w}")
    for d in fusion_result.get("disagreements", []):
        findings.append(f"Conflict: {d}")

    recommendations = [
        "Treat this verdict as a probabilistic screening indicator, not final legal proof.",
        "Preserve the original file untouched along with its SHA-256 hash ("
        + ctx.sha256[:16]
        + "...) and source context.",
    ]
    if fusion_result["verdict"] == "LIKELY FAKE":
        recommendations.append(
            "Verify provenance with the original publisher and, if harmful/fraudulent, report via 1930 or https://cybercrime.gov.in."
        )
    elif fusion_result["verdict"] == "INCONCLUSIVE":
        recommendations.append(
            "Submit the original unedited file to a certified digital forensics examiner for deeper inspection."
        )
    return findings, recommendations


def localize_findings_and_recommendations(
    findings: list[str],
    recommendations: list[str],
    target_lang: str,
) -> tuple[list[str], list[str], bool]:
    """Translate key findings/recommendations to Tamil or Hindi using ANTHROPIC_MODEL_FAST with
    fixed glossary, regex number/hash/URL/filename invariants, and back-translation verification.

    When ``ANTHROPIC_API_KEY`` is missing, returns fixed template-only text from ``core/i18n.py``.
    """
    from core.i18n import (
        check_translation_invariants,
        get_glossary,
        localize_item_template,
        normalize_lang_code,
    )

    lang_code = normalize_lang_code(target_lang)
    if lang_code == "en":
        return list(findings), list(recommendations), False

    if not ANTHROPIC_API_KEY:
        tpl_f = [localize_item_template(x, lang_code, kind="finding") for x in findings]
        tpl_r = [localize_item_template(x, lang_code, kind="recommendation") for x in recommendations]
        return tpl_f, tpl_r, False

    lang_name = "Tamil" if lang_code == "ta" else "Hindi"
    glossary_json = json.dumps(get_glossary(lang_code), ensure_ascii=False)

    def _translate_one(client: Any, item: str, *, extra_feedback: str = "") -> str:
        feedback_clause = f"\nPrevious attempt issue to fix: {extra_feedback}" if extra_feedback else ""
        prompt = (
            f"Translate this English forensic screening text into natural, formal {lang_name}.\n"
            f"Fixed terminology glossary (apply strictly): {glossary_json}\n"
            "STRICT RULES:\n"
            "1. NEVER translate or alter numbers (keep ASCII digits 0-9), SHA-256 hex hashes, URLs, filenames, "
            "verdict codes (REAL, LIKELY FAKE, INCONCLUSIVE), or tool identifiers (metadata, image_detector, etc.).\n"
            "2. Do not add or omit facts."
            f"{feedback_clause}\n\n"
            f"Original English text: {item}\n\n"
            'Return ONLY strict JSON: {"translation": "<translated text>"}'
        )
        msg = client.messages.create(
            model=ANTHROPIC_MODEL_FAST,
            max_tokens=600,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            cand = str(parsed.get("translation", "")).strip()
            if cand:
                return cand
        return raw

    def _verify_back_translation(client: Any, original: str, translated: str) -> tuple[bool, str]:
        prompt = (
            f"Translate the following {lang_name} forensic screening text back into English, then compare its meaning "
            "with the original English text (ignoring preserved code tokens, URLs, hashes, and numbers as long as they match).\n"
            f"Original English: {original}\n"
            f"{lang_name} text: {translated}\n\n"
            'Return ONLY strict JSON: {"back_translation": "<English>", "faithful": true|false, "issue": "<empty or brief issue>"}'
        )
        msg = client.messages.create(
            model=ANTHROPIC_MODEL_FAST,
            max_tokens=450,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return False, "Back-translation check did not return valid JSON."
        parsed = json.loads(m.group(0))
        faithful = bool(parsed.get("faithful", False))
        issue = str(parsed.get("issue", "")).strip()
        return faithful, issue

    def _localize_list(items: list[str], kind: str) -> tuple[list[str], bool]:
        out: list[str] = []
        any_llm = False
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY, timeout=25.0)
        except Exception as exc:
            logger.warning("Anthropic client unavailable for %s translation: %s", lang_name, exc)
            return [localize_item_template(x, lang_code, kind=kind) for x in items], False

        for src in items:
            chosen: str | None = None
            feedback = ""
            for attempt in range(2):
                try:
                    cand = _translate_one(client, src, extra_feedback=feedback)
                    inv_ok, inv_issue = check_translation_invariants(src, cand)
                    if not inv_ok:
                        feedback = inv_issue
                        logger.warning(
                            "Translation invariant failed for %s (attempt %d): %s",
                            lang_name,
                            attempt + 1,
                            inv_issue,
                        )
                        continue
                    bt_ok, bt_issue = _verify_back_translation(client, src, cand)
                    if bt_ok:
                        chosen = cand
                        any_llm = True
                        break
                    feedback = bt_issue or "Back-translation meaning diverged from original."
                    logger.warning(
                        "Back-translation check unfaithful for %s (attempt %d): %s",
                        lang_name,
                        attempt + 1,
                        feedback,
                    )
                except Exception as exc:
                    feedback = str(exc)
                    logger.warning("Translation attempt %d failed for %s: %s", attempt + 1, lang_name, exc)

            if chosen is not None:
                out.append(chosen)
            else:
                out.append(localize_item_template(src, lang_code, kind=kind))
        return out, any_llm

    tr_f, llm_f = _localize_list(findings, "finding")
    tr_r, llm_r = _localize_list(recommendations, "recommendation")
    return tr_f, tr_r, (llm_f or llm_r)


def run_detective_agent(
    ctx: MediaContext,
    *,
    language: str = "en",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Orchestrate forensic tools (Claude agent or fallback), self-verify, calibrate, and fuse verdict."""
    agent_mode = "deterministic-fallback"
    llm_summary: dict[str, Any] | None = None
    raw_tools: dict[str, dict[str, Any]] = {}
    claims: list[dict[str, Any]] = []
    scams: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    trace_meta: dict[str, Any] = {"messages": [], "tool_calls": [], "grounding_report": None}

    if ANTHROPIC_API_KEY:
        try:
            if progress_cb:
                progress_cb(0.10, "Starting Claude forensic detective agent...")
            raw_tools, claims, scams, llm_summary, trace_meta = _run_claude_agent_loop(
                ctx, progress_cb=progress_cb
            )
            agent_mode = f"claude-agent ({ANTHROPIC_MODEL})"
        except Exception as exc:
            logger.warning("Claude agent loop fell back to deterministic pipeline: %s", exc)
            raw_tools, claims, scams, skipped = _run_deterministic_plan(ctx, progress_cb=progress_cb)
            agent_mode = "deterministic-fallback (API error fallback)"
    else:
        raw_tools, claims, scams, skipped = _run_deterministic_plan(ctx, progress_cb=progress_cb)

    # Ensure tools_skipped reflects every unrun or inapplicable tool cleanly
    recorded_skip_names = {s["tool"] for s in skipped}
    for tname in ALL_TOOL_NAMES:
        if tname not in raw_tools and tname not in recorded_skip_names:
            skipped.append({"tool": tname, "reason": "Skipped by detective agent based on media context."})
        elif tname in raw_tools and not raw_tools[tname].get("applicable") and tname not in recorded_skip_names:
            skipped.append(
                {
                    "tool": tname,
                    "reason": " ".join(raw_tools[tname].get("evidence") or []) or "Precondition not met.",
                }
            )

    if progress_cb:
        progress_cb(0.90, "Running mask-and-retest self-verification...")
    verified_tools, verification_summary = verify_suspicious_regions(ctx, raw_tools)

    if progress_cb:
        progress_cb(0.95, "Calibrating confidence, OOD distance, and fusing verdict...")
    cal_report = calibrate_tool_outputs(verified_tools)
    fusion = fuse_verdict(cal_report, verification_summary)

    # Extract transcript/factcheck/scam warnings if present
    asr_res = verified_tools.get("asr", {})
    asr_info = (
        extract_transcript_info(asr_res)
        if asr_res.get("applicable")
        else {"transcript": "", "language": "", "segments": []}
    )
    if asr_info.get("transcript") and not scams:
        scams = detect_scam_patterns(asr_info["transcript"])
    if not claims and verified_tools.get("factcheck", {}).get("applicable"):
        for line in verified_tools["factcheck"].get("evidence", []):
            m = re.match(r"^\[(SUPPORTED|CONTRADICTED|UNVERIFIABLE)\]\s*(.+)$", line)
            if m:
                claims.append({"verdict": m.group(1), "claim": m.group(2), "rationale": "", "sources": []})

    tools_used = [name for name, res in verified_tools.items() if res.get("applicable")]

    if llm_summary:
        key_findings = llm_summary["key_findings"]
        recommendations = llm_summary["recommendations"]
        # Reconcile LLM summary strictly with deterministic safety rules (disagreements / OOD / verification)
        if verification_summary.get("clues_checked", 0) > 0:
            key_findings.append(f"Self-verification summary: {verification_summary['summary_line']}.")
        for w in fusion["warnings"]:
            if w not in key_findings:
                key_findings.append(w)
        disagreements = sorted(set(llm_summary["disagreements"] + fusion["disagreements"]))
    else:
        key_findings, recommendations = _synthesize_fallback_findings(
            ctx, verified_tools, verification_summary, fusion
        )
        disagreements = fusion["disagreements"]

    for sc in scams:
        warn_msg = f"Scam warning ({sc['category']}): {sc['warning']}"
        if warn_msg not in key_findings:
            key_findings.append(warn_msg)

    grounding_report = trace_meta.get("grounding_report")
    if grounding_report is None:
        tool_only_findings = [
            f"{name}: fake_score={res['fake_score']:.2f}, confidence={res['confidence']:.2f} — "
            + " ".join(res.get("evidence", [])[:2])
            for name, res in raw_tools.items()
            if res.get("applicable") and name != "asr"
        ]
        grounding_report = {
            **check_grounding(tool_only_findings, raw_tools),
            "retried": False,
            "correction_model": None,
            "dropped_count": 0,
            "dropped_findings": [],
        }

    key_findings, recommendations, was_translated = localize_findings_and_recommendations(
        key_findings, recommendations, language
    )

    warnings_out = list(fusion["warnings"])
    dropped_count = int(grounding_report.get("dropped_count") or 0)
    if dropped_count > 0:
        removed_note = f"{dropped_count} findings removed: not supported by tool output"
        key_findings.append(removed_note)
        warnings_out.append(removed_note)

    if not trace_meta.get("tool_calls"):
        trace_meta["tool_calls"] = [
            {
                "turn": idx + 1,
                "id": f"det_{idx + 1}",
                "tool": name,
                "canonical_tool": name,
                "input": {},
                "result": res,
            }
            for idx, (name, res) in enumerate(raw_tools.items())
        ]

    trace_path = _save_agent_trace(
        ctx.case_id,
        {
            "case_id": ctx.case_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "agent_mode": agent_mode,
            "messages": trace_meta.get("messages", []),
            "tool_calls": trace_meta.get("tool_calls", []),
            "results": raw_tools,
            "grounding_report": grounding_report,
        },
    )
    trace_uri = trace_path.resolve().as_uri()
    recommendations.append(f"Agent trace: [outputs/traces/{trace_path.name}]({trace_uri})")

    final_agent_json = validate_agent_json(
        {
            "verdict": fusion["verdict"],
            "confidence": fusion["confidence"],
            "key_findings": key_findings,
            "tools_used": tools_used,
            "tools_skipped": skipped,
            "disagreements": disagreements,
            "recommendations": recommendations,
        }
    )

    # Pick best visual heatmap to surface in UI/PDF
    best_heatmap: str | None = None
    best_score = -1.0
    for candidate_tool in ("image_detector", "reconstruction", "physics_checker", "lipsync"):
        t_res = verified_tools.get(candidate_tool)
        if t_res and t_res.get("applicable") and t_res.get("heatmap_path"):
            if float(t_res.get("fake_score", 0.0)) > best_score:
                best_score = float(t_res.get("fake_score", 0.0))
                best_heatmap = t_res["heatmap_path"]

    voice_res = verified_tools.get("voice_detector", {})
    voice_timeline_path = (
        voice_res.get("heatmap_path") if voice_res.get("applicable") else None
    )
    voice_timeline = (
        extract_voice_timeline(voice_res)
        if voice_res.get("applicable")
        else {"timeline": [], "suspicious_ranges": []}
    )

    return {
        "agent_mode": agent_mode,
        "language": language,
        "translated_findings": was_translated,
        "case": ctx.to_dict(),
        "agent_output": final_agent_json,
        "verdict": fusion["verdict"],
        "confidence": fusion["confidence"],
        "confidence_pct": fusion["confidence_pct"],
        "fused_fake_score": fusion["fused_fake_score"],
        "warnings": warnings_out,
        "disagreements": disagreements,
        "ood_score": cal_report["max_ood_score"],
        "is_ood": cal_report["is_ood"],
        "verification": verification_summary,
        "grounding": grounding_report,
        "trace_path": str(trace_path),
        "trace_link": trace_uri,
        "tools": cal_report["tools"],
        "transcript": asr_info.get("transcript", ""),
        "speech_language": asr_info.get("language", ""),
        "speech_segments": asr_info.get("segments", []),
        "asr_confidence": float(asr_res.get("confidence", 0.0)) if asr_res.get("applicable") else 0.0,
        "factcheck_claims": claims,
        "scam_patterns": scams,
        "best_heatmap_path": best_heatmap,
        "voice_timeline_path": voice_timeline_path,
        "voice_timeline": voice_timeline,
    }

