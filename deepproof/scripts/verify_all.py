"""Comprehensive end-to-end readiness verification harness for DeepProof-GenAI."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import numpy as np
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from core.agent import localize_findings_and_recommendations, run_detective_agent  # noqa: E402
from core.i18n import check_translation_invariants  # noqa: E402
from core.report import generate_pdf_report  # noqa: E402
from core.router import route_media  # noqa: E402
from tools.base import validate_tool_result  # noqa: E402
from tools.factcheck import verify_transcript_claims  # noqa: E402
from tools.semantic_inspector import run_semantic_inspector  # noqa: E402


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


@contextmanager
def _unset_anthropic_key() -> Iterator[None]:
    """Temporarily clear ANTHROPIC_API_KEY across env, config, and core.agent for fallback verification."""
    orig_env = os.environ.get("ANTHROPIC_API_KEY")
    orig_cfg = config.ANTHROPIC_API_KEY
    os.environ["ANTHROPIC_API_KEY"] = ""
    with (
        patch.object(config, "ANTHROPIC_API_KEY", ""),
        patch("core.agent.ANTHROPIC_API_KEY", ""),
    ):
        try:
            yield
        finally:
            config.ANTHROPIC_API_KEY = orig_cfg
            if orig_env is None:
                os.environ.pop("ANTHROPIC_API_KEY", None)
            else:
                os.environ["ANTHROPIC_API_KEY"] = orig_env


def check_config() -> CheckResult:
    """Check 1: ANTHROPIC_API_KEY present and configured Claude models respond to a 1-token call."""
    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return CheckResult("1. Config", False, "ANTHROPIC_API_KEY is missing/empty.")

    models = [config.ANTHROPIC_MODEL]
    if config.ANTHROPIC_MODEL_FAST and config.ANTHROPIC_MODEL_FAST not in models:
        models.append(config.ANTHROPIC_MODEL_FAST)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=20.0)
        responded: list[str] = []
        for model_id in models:
            resp = client.messages.create(
                model=model_id,
                max_tokens=1,
                temperature=0.0,
                messages=[{"role": "user", "content": "ok"}],
            )
            if not getattr(resp, "content", None):
                return CheckResult("1. Config", False, f"Empty response from model {model_id}.")
            responded.append(model_id)
        return CheckResult("1. Config", True, f"Models responded (1-token): {', '.join(responded)}")
    except Exception as exc:
        return CheckResult("1. Config", False, f"1-token API probe failed: {type(exc).__name__}: {exc}")


def check_agent_mode(sample_img: Path) -> CheckResult:
    """Check 2: Analyse samples/demo_real_portrait.png in agent mode; check engine, trace, grounding."""
    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return CheckResult("2. Agent", False, "ANTHROPIC_API_KEY is missing; cannot run agent mode.")
    if not sample_img.exists():
        return CheckResult("2. Agent", False, f"Missing sample file: {sample_img}")

    try:
        ctx = route_media(sample_img)
        res = run_detective_agent(ctx, language="en")
        agent_mode_raw = str(res.get("agent_mode", ""))
        derived_engine = res.get("engine_mode") or (
            "agent" if agent_mode_raw.startswith("claude-agent") else "deterministic"
        )
        if derived_engine != "agent":
            return CheckResult("2. Agent", False, f"Expected engine_mode=='agent', got {agent_mode_raw!r}.")

        trace_path = Path(str(res.get("trace_path") or ""))
        if not trace_path.exists():
            return CheckResult("2. Agent", False, f"Trace file missing: {trace_path}")

        grounding = res.get("grounding") or {}
        ungrounded = grounding.get("ungrounded") or []
        if not grounding.get("ok") or len(ungrounded) > 0:
            return CheckResult(
                "2. Agent",
                False,
                f"Grounding check reported {len(ungrounded)} ungrounded finding(s).",
            )

        return CheckResult(
            "2. Agent",
            True,
            f"engine_mode=agent, trace={trace_path.name}, ungrounded=0, verdict={res.get('verdict')}",
        )
    except Exception as exc:
        return CheckResult("2. Agent", False, f"Agent run failed: {type(exc).__name__}: {exc}")


def check_fallback_mode(sample_img: Path) -> CheckResult:
    """Check 3: Repeat analysis with key unset; verify deterministic mode succeeds cleanly."""
    if not sample_img.exists():
        return CheckResult("3. Fallback", False, f"Missing sample file: {sample_img}")

    try:
        with _unset_anthropic_key():
            ctx = route_media(sample_img)
            res = run_detective_agent(ctx, language="en")
        mode = str(res.get("agent_mode", ""))
        if not mode.startswith("deterministic"):
            return CheckResult("3. Fallback", False, f"Unexpected agent_mode={mode!r}.")
        if res.get("verdict") not in {"REAL", "LIKELY FAKE", "INCONCLUSIVE"}:
            return CheckResult("3. Fallback", False, f"Invalid verdict: {res.get('verdict')!r}")
        return CheckResult(
            "3. Fallback",
            True,
            f"agent_mode={mode}, verdict={res['verdict']} ({res['confidence_pct']}%)",
        )
    except Exception as exc:
        return CheckResult("3. Fallback", False, f"Fallback exception: {type(exc).__name__}: {exc}")


def check_semantic_inspector(sample_img: Path) -> CheckResult:
    """Check 4: semantic_inspector returns valid JSON result and logs token usage."""
    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return CheckResult("4. Semantic Inspector", False, "ANTHROPIC_API_KEY is missing.")
    if not sample_img.exists():
        return CheckResult("4. Semantic Inspector", False, f"Missing sample file: {sample_img}")

    sem_logger = logging.getLogger("deepproof.tools.semantic_inspector")
    handler = _ListLogHandler()
    old_level = sem_logger.level
    sem_logger.setLevel(logging.INFO)
    sem_logger.addHandler(handler)
    try:
        ctx = route_media(sample_img)
        res = run_semantic_inspector(ctx)
        validate_tool_result(res)
        if not res.get("applicable") or res.get("error"):
            return CheckResult(
                "4. Semantic Inspector",
                False,
                f"applicable={res.get('applicable')} error={res.get('error')}",
            )
        joined_logs = "\n".join(handler.records)
        if "input_tokens=" not in joined_logs or "output_tokens=" not in joined_logs:
            return CheckResult(
                "4. Semantic Inspector",
                False,
                "Token usage not found in semantic_inspector logs.",
            )
        return CheckResult(
            "4. Semantic Inspector",
            True,
            f"score={res['fake_score']:.2f}, conf={res['confidence']:.2f}, token usage logged",
        )
    except Exception as exc:
        return CheckResult("4. Semantic Inspector", False, f"{type(exc).__name__}: {exc}")
    finally:
        sem_logger.removeHandler(handler)
        sem_logger.setLevel(old_level)


def check_factcheck() -> CheckResult:
    """Check 5: 3-claim transcript yields SUPPORTED, CONTRADICTED, UNVERIFIABLE with proper sources."""
    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return CheckResult("5. Fact-check", False, "ANTHROPIC_API_KEY is missing.")

    transcript = (
        "The Eiffel Tower is in Paris, France and was completed in 1889. "
        "India launched the Apollo 11 spacecraft from Sriharikota in 1969. "
        "On November 29, 2003, an unlisted clerk named Zorgblat Q. Brimble lost an orange umbrella in Ward 942."
    )
    try:
        claims, _scams, res = verify_transcript_claims(transcript)
        validate_tool_result(res)
        if not res.get("applicable") or len(claims) < 3:
            return CheckResult(
                "5. Fact-check",
                False,
                f"Expected >=3 evaluated claims, got {len(claims)} (applicable={res.get('applicable')}).",
            )
        expected_order = ["SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"]
        got_verdicts = [str(c.get("verdict", "")).upper() for c in claims[:3]]
        if got_verdicts != expected_order:
            return CheckResult(
                "5. Fact-check",
                False,
                f"Expected verdicts {expected_order}, got {got_verdicts}.",
            )
        if not claims[0].get("sources") or not claims[1].get("sources"):
            return CheckResult(
                "5. Fact-check",
                False,
                "SUPPORTED and CONTRADICTED claims must include non-empty sources.",
            )
        if claims[2].get("sources"):
            return CheckResult(
                "5. Fact-check",
                False,
                f"UNVERIFIABLE claim unexpectedly had sources: {claims[2].get('sources')}",
            )
        return CheckResult(
            "5. Fact-check",
            True,
            f"Labels={got_verdicts} with sources on first two claims and none on third",
        )
    except Exception as exc:
        return CheckResult("5. Fact-check", False, f"{type(exc).__name__}: {exc}")


def check_translation_pdfs(sample_img: Path, out_dir: Path) -> CheckResult:
    """Check 6: EN/TA/HI PDFs exist, Indic glyphs extract cleanly, numbers match EN, back-translation faithful=true."""
    api_key = str(getattr(config, "ANTHROPIC_API_KEY", "") or "").strip()
    if not api_key:
        return CheckResult("6. Translation", False, "ANTHROPIC_API_KEY is missing; cannot verify LLM back-translation.")
    if not sample_img.exists():
        return CheckResult("6. Translation", False, f"Missing sample file: {sample_img}")

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        ctx = route_media(sample_img)
        analysis = run_detective_agent(ctx, language="en")
        en_findings = list(analysis.get("agent_output", {}).get("key_findings") or [])
        en_recs = list(analysis.get("agent_output", {}).get("recommendations") or [])

        tr_ta_f, tr_ta_r, ta_faithful = localize_findings_and_recommendations(en_findings, en_recs, "ta")
        tr_hi_f, tr_hi_r, hi_faithful = localize_findings_and_recommendations(en_findings, en_recs, "hi")
        if not (ta_faithful and hi_faithful):
            return CheckResult(
                "6. Translation",
                False,
                f"Back-translation faithful check did not pass for both (ta={ta_faithful}, hi={hi_faithful}).",
            )

        for src, dst in (
            list(zip(en_findings, tr_ta_f))
            + list(zip(en_findings, tr_hi_f))
            + list(zip(en_recs, tr_ta_r))
            + list(zip(en_recs, tr_hi_r))
        ):
            ok_num, issue = check_translation_invariants(src, dst)
            if not ok_num:
                return CheckResult("6. Translation", False, f"Number/invariant mismatch: {issue}")

        lang_payloads = {
            "en": analysis,
            "ta": {
                **analysis,
                "language": "ta",
                "translated_findings": True,
                "agent_output": {**analysis["agent_output"], "key_findings": tr_ta_f, "recommendations": tr_ta_r},
            },
            "hi": {
                **analysis,
                "language": "hi",
                "translated_findings": True,
                "agent_output": {**analysis["agent_output"], "key_findings": tr_hi_f, "recommendations": tr_hi_r},
            },
        }

        extracted: dict[str, str] = {}
        for lang_code, payload in lang_payloads.items():
            pdf_path = Path(
                generate_pdf_report(
                    payload,
                    language=lang_code,
                    output_path=out_dir / f"verify_all_{lang_code}.pdf",
                )
            )
            if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
                return CheckResult("6. Translation", False, f"PDF missing or too small: {pdf_path}")
            doc = pymupdf.open(pdf_path)
            txt = "\n".join(page.get_text() for page in doc)
            doc.close()
            if "\ufffd" in txt:
                return CheckResult("6. Translation", False, f"Replacement tofu glyph found in {lang_code} PDF.")
            extracted[lang_code] = txt

        if not re.search(r"[\u0B80-\u0BFF]{3,}", extracted["ta"]):
            return CheckResult("6. Translation", False, "No Tamil glyphs extracted from TA PDF.")
        if not re.search(r"[\u0900-\u097F]{3,}", extracted["hi"]):
            return CheckResult("6. Translation", False, "No Devanagari glyphs extracted from HI PDF.")

        conf_str = f"{float(analysis['confidence_pct']):.1f}"
        case_id = str((analysis.get("case") or {}).get("case_id") or "")
        for code in ("ta", "hi"):
            if conf_str not in extracted[code] or "1930" not in extracted[code]:
                return CheckResult(
                    "6. Translation",
                    False,
                    f"Key numeric fields ({conf_str} / 1930) missing from {code} PDF.",
                )
            if case_id and case_id not in extracted[code]:
                return CheckResult(
                    "6. Translation",
                    False,
                    f"Case ID {case_id} missing from {code} PDF.",
                )

        return CheckResult("6. Translation", True, "EN/TA/HI PDFs verified, glyphs rendered, numbers & faithful=true OK")
    except Exception as exc:
        return CheckResult("6. Translation", False, f"{type(exc).__name__}: {exc}")


def check_artifacts(data_dir: Path) -> CheckResult:
    """Check 7: Required artifacts exist and reference sets are non-seed (count > 100 and stats present)."""
    cal_json = data_dir / "calibration.json"
    probe_file = data_dir / "clip_probe.joblib"
    img_ref = data_dir / "reference_embeddings.npz"
    voice_ref = data_dir / "voice_reference_embeddings.npz"

    issues: list[str] = []
    missing = [p.name for p in (cal_json, probe_file, img_ref, voice_ref) if not p.exists()]
    if missing:
        issues.append(f"Missing artifact(s): {', '.join(missing)}")

    try:
        if cal_json.exists():
            json.loads(cal_json.read_text(encoding="utf-8"))
        for label, npz_path in (("image_ref", img_ref), ("voice_ref", voice_ref)):
            if not npz_path.exists():
                continue
            with np.load(npz_path, allow_pickle=True) as npz:
                files = set(npz.files)
                embs = npz["embeddings"] if "embeddings" in files else None
                cnt = int(embs.shape[0]) if embs is not None and embs.ndim >= 1 else 0
                has_stats = "stats" in files or ({"loo_mean", "loo_std"} <= files)
                if cnt <= 100:
                    issues.append(f"{label} count={cnt} (need >100)")
                if not has_stats:
                    issues.append(f"{label} missing 'stats' entry")
        if issues:
            return CheckResult("7. Artifacts", False, "; ".join(issues))
        return CheckResult("7. Artifacts", True, "All 4 artifacts exist with non-seed (>100) reference embeddings + stats")
    except Exception as exc:
        return CheckResult("7. Artifacts", False, f"Artifact validation error: {type(exc).__name__}: {exc}")


def check_eval_outputs(data_dir: Path, eval_dir: Path) -> CheckResult:
    """Check 8: outputs/eval/results.md and ablation CSVs exist and are newer than data/calibration.json."""
    cal_json = data_dir / "calibration.json"
    results_md = eval_dir / "results.md"
    ablation_csv = eval_dir / "ablation_table.csv"
    robustness_csv = eval_dir / "robustness_curves.csv"

    required = [results_md, ablation_csv, robustness_csv]
    missing = [str(p.relative_to(ROOT_DIR) if ROOT_DIR in p.parents else p) for p in required if not p.exists()]
    if missing:
        return CheckResult("8. Eval Outputs", False, f"Missing eval file(s): {', '.join(missing)}")
    if not cal_json.exists():
        return CheckResult("8. Eval Outputs", False, "data/calibration.json missing for timestamp comparison.")

    cal_mtime = cal_json.stat().st_mtime
    stale = [p.name for p in required if p.stat().st_mtime <= cal_mtime]
    if stale:
        return CheckResult("8. Eval Outputs", False, f"Older than calibration.json: {', '.join(stale)}")

    return CheckResult("8. Eval Outputs", True, "results.md and ablation CSVs exist and are newer than calibration.json")


def run_all_checks(
    *,
    root_dir: Path = ROOT_DIR,
) -> list[CheckResult]:
    """Run all 8 end-to-end checks and return their CheckResult list."""
    samples_dir = root_dir / "samples"
    data_dir = root_dir / "data"
    eval_dir = root_dir / "outputs" / "eval"
    reports_dir = root_dir / "outputs" / "reports"
    sample_img = samples_dir / "demo_real_portrait.png"

    return [
        check_config(),
        check_agent_mode(sample_img),
        check_fallback_mode(sample_img),
        check_semantic_inspector(sample_img),
        check_factcheck(),
        check_translation_pdfs(sample_img, reports_dir),
        check_artifacts(data_dir),
        check_eval_outputs(data_dir, eval_dir),
    ]


def format_results_table(results: list[CheckResult]) -> str:
    """Format PASS/FAIL summary table and totals."""
    lines = [
        "=== DeepProof-GenAI Verification Summary ===",
        f"{'Check':<24} {'Status':<8} Details",
        "-" * 96,
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"{r.name:<24} {status:<8} {r.detail}")
    lines.append("-" * 96)
    passed_n = sum(1 for r in results if r.passed)
    total_n = len(results)
    lines.append(f"Final Summary: {passed_n}/{total_n} PASSED, {total_n - passed_n}/{total_n} FAILED")
    return "\n".join(lines)


def main() -> int:
    results = run_all_checks()
    print(format_results_table(results))
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

