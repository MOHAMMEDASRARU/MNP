"""Unit tests for tools/factcheck.py."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tools.base import validate_tool_result
from tools.factcheck import detect_scam_patterns, run_factcheck, verify_transcript_claims


def test_factcheck_empty_transcript() -> None:
    res = run_factcheck("")
    validate_tool_result(res)
    assert res["applicable"] is False


def test_scam_pattern_detection_multilingual_without_api_key() -> None:
    transcript = (
        "This is urgent from CBI cyber cell! There is an arrest warrant unless you share "
        "your OTP and transfer money via UPI immediately. "
        "உடனடியாக உங்கள் வங்கி விவரம் மற்றும் ஓடிபி அனுப்பவும்."
    )
    patterns = detect_scam_patterns(transcript)
    cats = {p["category"] for p in patterns}
    assert "urgency" in cats
    assert "otp_or_bank_details" in cats
    assert "official_or_relative_impersonation" in cats
    assert "money_transfer_request" in cats

    with patch("tools.factcheck.config.ANTHROPIC_API_KEY", ""):
        claims, scams, res = verify_transcript_claims(transcript)

    validate_tool_result(res)
    assert res["applicable"] is False
    assert claims == []
    assert len(scams) >= 4
    assert any("ANTHROPIC_API_KEY is missing" in e for e in res["evidence"])
    assert any("Scam pattern warning" in e for e in res["evidence"])


def test_factcheck_claude_extraction_multilingual_and_source_guard() -> None:
    transcript = (
        "ஈபிள் கோபுரம் பாரிஸ் நகரில் உள்ளது மற்றும் 1889 இல் திறக்கப்பட்டது. "
        "India launched a mission to Jupiter in 2029. "
        "Some random unverifiable personal rumor about yesterday."
    )

    extract_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    [
                        {
                            "claim": "ஈபிள் கோபுரம் பாரிஸ் நகரில் உள்ளது மற்றும் 1889 இல் திறக்கப்பட்டது.",
                            "english_query": "Eiffel Tower Paris opened 1889",
                        },
                        {
                            "claim": "India launched a mission to Jupiter in 2029.",
                            "english_query": "India mission to Jupiter 2029",
                        },
                        {
                            "claim": "Unverifiable private claim with zero search results.",
                            "english_query": "obscure_nonexistent_xyz_claim_999",
                        },
                    ]
                ),
            )
        ]
    )
    eval_supported = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps({"verdict": "SUPPORTED", "reason": "Confirmed by Eiffel Tower Wikipedia history."}),
            )
        ]
    )
    eval_contradicted = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps({"verdict": "CONTRADICTED", "reason": "No Indian Jupiter mission in 2029."}),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [extract_resp, eval_supported, eval_contradicted]

    def _fake_search(query: str, max_results: int = 4) -> list[dict[str, str]]:
        if "Eiffel" in query:
            return [
                {
                    "title": "Eiffel Tower",
                    "snippet": "The Eiffel Tower in Paris opened in 1889.",
                    "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                }
            ]
        if "Jupiter" in query:
            return [
                {
                    "title": "ISRO missions",
                    "snippet": "India has not launched a Jupiter mission in 2029.",
                    "url": "https://example.org/isro-check",
                }
            ]
        return []  # Zero sources -> must force UNVERIFIABLE without even trusting model claims

    with (
        patch("tools.factcheck.config.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
        patch("tools.factcheck.search_web_evidence", side_effect=_fake_search),
    ):
        claims, scams, res = verify_transcript_claims(transcript)

    validate_tool_result(res)
    assert res["applicable"] is True
    assert len(claims) == 3
    by_verdict = {c["verdict"]: c for c in claims}
    assert "SUPPORTED" in by_verdict and by_verdict["SUPPORTED"]["sources"]
    assert "CONTRADICTED" in by_verdict and by_verdict["CONTRADICTED"]["sources"]
    assert "UNVERIFIABLE" in by_verdict and by_verdict["UNVERIFIABLE"]["sources"] == []
