"""Unit and integration tests for multilingual translation reliability, invariants, and EN/TA/HI PDFs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf

import config
from core.agent import localize_findings_and_recommendations, run_detective_agent
from core.i18n import (
    check_translation_invariants,
    get_glossary,
    localize_item_template,
)
from core.report import generate_pdf_report
from core.router import route_media


def test_glossary_and_invariant_checks() -> None:
    ta_glossary = get_glossary("ta")
    hi_glossary = get_glossary("hi")
    for req_key in ("REAL", "LIKELY FAKE", "INCONCLUSIVE", "image_detector", "heatmap", "confidence", "screening tool", "not legal proof"):
        assert req_key in ta_glossary
        assert req_key in hi_glossary

    src = "image_detector score 0.854 on sample_frame.png hash a1b2c3d4e5f6 at https://example.org/check"
    good_tr = "image_detector மதிப்பெண் 0.854 sample_frame.png ஹாஷ் a1b2c3d4e5f6 https://example.org/check"
    ok, issue = check_translation_invariants(src, good_tr)
    assert ok is True and issue == ""

    # Changed number fails
    ok_num, _ = check_translation_invariants(src, good_tr.replace("0.854", "0.99"))
    assert ok_num is False

    # Non-ASCII localized digits fail
    ok_indic, _ = check_translation_invariants("score 0.85", "स्कोर ०.८५")
    assert ok_indic is False

    # Altered URL / filename / hash fails
    ok_url, _ = check_translation_invariants(src, good_tr.replace("https://example.org/check", "https://bad.org"))
    assert ok_url is False
    ok_fn, _ = check_translation_invariants(src, good_tr.replace("sample_frame.png", "other.png"))
    assert ok_fn is False
    ok_hash, _ = check_translation_invariants(src, good_tr.replace("a1b2c3d4e5f6", "deadbeef"))
    assert ok_hash is False


def test_localize_uses_fast_model_glossary_and_passes_faithful_back_translation() -> None:
    finding = "image_detector: fake_score=0.82, confidence=0.76 — heatmap indicates LIKELY FAKE."
    tr_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "translation": (
                            "image_detector: போலி மதிப்பெண்=0.82, நம்பகத்தன்மை=0.76 — "
                            "வெப்பப்படம் LIKELY FAKE எனக் காட்டுகிறது."
                        )
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )
    bt_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "back_translation": "image_detector: fake_score=0.82, confidence=0.76 — heatmap indicates LIKELY FAKE.",
                        "faithful": True,
                        "issue": "",
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [tr_resp, bt_resp]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("core.agent.ANTHROPIC_MODEL_FAST", "claude-haiku-4-5-20251001"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        tr_f, tr_r, was_llm = localize_findings_and_recommendations([finding], [], "ta")

    assert was_llm is True
    assert len(tr_f) == 1
    assert tr_r == []
    assert "0.82" in tr_f[0] and "0.76" in tr_f[0]
    assert "வெப்பப்படம்" in tr_f[0]
    assert mock_client.messages.create.call_count == 2
    for call in mock_client.messages.create.call_args_list:
        assert call.kwargs["model"] == "claude-haiku-4-5-20251001"
    # Prompt includes fixed glossary terms
    first_prompt = mock_client.messages.create.call_args_list[0].kwargs["messages"][0]["content"]
    assert "வெப்பப்படம்" in first_prompt and "நம்பகத்தன்மை" in first_prompt


def test_localize_retries_once_then_falls_back_to_template_when_unfaithful() -> None:
    finding = "image_detector: fake_score=0.88, confidence=0.74 — synthetic facial edges."
    tr1 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"translation": "image_detector: स्कोर 0.88, विश्वास 0.74 गलत अर्थ।"}, ensure_ascii=False))]
    )
    bt1 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"back_translation": "wrong meaning", "faithful": False, "issue": "Altered meaning"}))]
    )
    tr2 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"translation": "image_detector: स्कोर 0.88, विश्वास 0.74 अभी भी गलत।"}, ensure_ascii=False))]
    )
    bt2 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"back_translation": "still off", "faithful": False, "issue": "Still unfaithful"}))]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [tr1, bt1, tr2, bt2]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("core.agent.ANTHROPIC_MODEL_FAST", "claude-haiku-4-5-20251001"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        tr_f, _, was_llm = localize_findings_and_recommendations([finding], [], "hi")

    assert mock_client.messages.create.call_count == 4
    assert was_llm is False
    expected_tpl = localize_item_template(finding, "hi", kind="finding")
    assert tr_f[0] == expected_tpl
    assert "0.88" in tr_f[0] and "0.74" in tr_f[0]
    assert re.search(r"[\u0900-\u097F]", tr_f[0])


def test_localize_rejects_modified_numbers_and_recovers_on_retry() -> None:
    finding = "image_detector: fake_score=0.61, confidence=0.70 — ambiguous edges."
    bad_num_tr = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"translation": "image_detector: स्कोर 0.99, विश्वास 0.70."}, ensure_ascii=False))]
    )
    good_tr = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"translation": "image_detector: नकली स्कोर=0.61, विश्वास=0.70 — अस्पष्ट किनारे।"}, ensure_ascii=False))]
    )
    good_bt = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"back_translation": finding, "faithful": True, "issue": ""}))]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [bad_num_tr, good_tr, good_bt]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        tr_f, _, was_llm = localize_findings_and_recommendations([finding], [], "hi")

    assert was_llm is True
    assert mock_client.messages.create.call_count == 3
    assert "0.61" in tr_f[0] and "0.99" not in tr_f[0]


def test_localize_without_api_key_uses_template_only_text() -> None:
    findings = [
        "image_detector: fake_score=0.25, confidence=0.80 — natural photo statistics.",
        "Region self-verification: Clues checked: 2, confirmed: 1, discarded: 1.",
    ]
    recs = [
        "Treat this verdict as a probabilistic screening indicator, not final legal proof.",
        "Preserve the original file untouched along with its SHA-256 hash (a1b2c3d4e5f67890...).",
    ]
    with patch("core.agent.ANTHROPIC_API_KEY", ""):
        tr_ta_f, tr_ta_r, llm_ta = localize_findings_and_recommendations(findings, recs, "ta")
        tr_hi_f, tr_hi_r, llm_hi = localize_findings_and_recommendations(findings, recs, "hi")

    assert llm_ta is False and llm_hi is False
    assert any(re.search(r"[\u0B80-\u0BFF]", line) for line in tr_ta_f)
    assert any(re.search(r"[\u0B80-\u0BFF]", line) for line in tr_ta_r)
    assert any(re.search(r"[\u0900-\u097F]", line) for line in tr_hi_f)
    assert any(re.search(r"[\u0900-\u097F]", line) for line in tr_hi_r)
    assert "0.25" in tr_ta_f[0] and "0.80" in tr_ta_f[0]
    assert "a1b2c3d4e5f67890" in tr_ta_r[1] and "a1b2c3d4e5f67890" in tr_hi_r[1]


def test_sample_pdfs_en_ta_hi_render_glyphs_cleanly(
    sample_image_path: Path, tmp_path: Path
) -> None:
    ctx = route_media(sample_image_path)
    with patch("core.agent.ANTHROPIC_API_KEY", ""):
        base_analysis = run_detective_agent(ctx, language="en")

    for lang, script_re in (
        ("en", re.compile(r"[A-Za-z]{4,}")),
        ("ta", re.compile(r"[\u0B80-\u0BFF]{3,}")),
        ("hi", re.compile(r"[\u0900-\u097F]{3,}")),
    ):
        out_pdf = tmp_path / f"sample_{lang}.pdf"
        generated = generate_pdf_report(base_analysis, language=lang, output_path=out_pdf)
        assert Path(generated).exists()
        assert Path(generated).stat().st_size > 10_000

        doc = pymupdf.open(generated)
        extracted = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert "\ufffd" not in extracted
        assert ctx.sha256 in extracted
        assert script_re.search(extracted) is not None

