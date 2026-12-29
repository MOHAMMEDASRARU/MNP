"""Unit tests for core/agent.py (no-LLM fallback and mocked Claude tool-calling loop)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.agent import run_detective_agent, validate_agent_json
from core.router import route_media


def test_agent_fallback_on_image(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    with patch("core.agent.ANTHROPIC_API_KEY", ""):
        res = run_detective_agent(ctx, language="en")

    out = res["agent_output"]
    validate_agent_json(out)
    assert out["verdict"] in {"REAL", "LIKELY FAKE", "INCONCLUSIVE"}
    assert "image_detector" in out["tools_used"]
    assert "reconstruction" in out["tools_used"]
    skipped_names = {s["tool"] for s in out["tools_skipped"]}
    assert "asr" in skipped_names
    assert "lipsync" in skipped_names
    assert res["verification"]["summary_line"].startswith("Clues checked:")


def test_agent_fallback_on_audio(sample_audio_wav_path: Path) -> None:
    ctx = route_media(sample_audio_wav_path)
    with patch("core.agent.ANTHROPIC_API_KEY", ""):
        res = run_detective_agent(ctx, language="en")

    out = res["agent_output"]
    validate_agent_json(out)
    assert "voice_detector" in out["tools_used"]
    skipped_names = {s["tool"] for s in out["tools_skipped"]}
    assert "image_detector" in skipped_names
    assert "lipsync" in skipped_names


def test_agent_claude_tool_calling_loop(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)

    turn1_resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="tool_use", id="tu_1", name="inspect_metadata", input={}),
            SimpleNamespace(type="tool_use", id="tu_2", name="detect_image_forgery", input={}),
        ]
    )
    turn2_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "REAL",
                        "confidence": 0.72,
                        "key_findings": ["Metadata and visual detectors ran cleanly."],
                        "tools_used": ["metadata", "image_detector"],
                        "tools_skipped": [{"tool": "asr", "reason": "Image input has no audio."}],
                        "disagreements": [],
                        "recommendations": ["Screening indicator only; preserve SHA-256."],
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [turn1_resp, turn2_resp]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test-key"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_detective_agent(ctx, language="en")

    assert res["agent_mode"].startswith("claude-agent")
    assert mock_client.messages.create.call_count == 2
    validate_agent_json(res["agent_output"])
    assert "metadata" in res["agent_output"]["tools_used"]
    assert "image_detector" in res["agent_output"]["tools_used"]


def test_agent_grounded_output_saves_trace_and_uses_prompt_caching(
    sample_image_path: Path, tmp_path: Path
) -> None:
    ctx = route_media(sample_image_path)

    turn1_resp = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="detect_image_forgery", input={})]
    )
    turn2_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "REAL",
                        "confidence": 0.70,
                        "key_findings": ["image_detector completed analysis cleanly."],
                        "tools_used": ["image_detector"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": ["Treat as a screening indicator only."],
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [turn1_resp, turn2_resp]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test-key"),
        patch("core.agent.OUTPUTS_DIR", tmp_path),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_detective_agent(ctx, language="en")

    assert mock_client.messages.create.call_count == 2
    assert res["grounding"]["ok"] is True
    assert res["grounding"]["retried"] is False

    # Verify prompt cache breakpoints on system and final tool definition
    first_kwargs = mock_client.messages.create.call_args_list[0].kwargs
    assert isinstance(first_kwargs["system"], list)
    assert first_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first_kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}

    # Verify trace file exists with messages, tool_calls, results, grounding_report + link in result
    trace_file = Path(res["trace_path"])
    assert trace_file.exists()
    assert trace_file == tmp_path / "traces" / f"{ctx.case_id}.json"
    assert any(trace_file.name in rec for rec in res["agent_output"]["recommendations"])
    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
    for key in ("messages", "tool_calls", "results", "grounding_report"):
        assert key in trace_data
    assert len(trace_data["tool_calls"]) == 1


def test_agent_removes_invented_number_after_one_correction_attempt(
    sample_image_path: Path, tmp_path: Path
) -> None:
    ctx = route_media(sample_image_path)

    turn1_resp = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="inspect_metadata", input={})]
    )
    turn2_ungrounded = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "LIKELY FAKE",
                        "confidence": 0.80,
                        "key_findings": [
                            "metadata inspection ran cleanly.",
                            "Invented tampering metric 0.997 proves forgery.",
                        ],
                        "tools_used": ["metadata"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": ["Review original file."],
                    }
                ),
            )
        ]
    )
    # Correction step still includes the invented number -> must be dropped cleanly
    turn3_still_ungrounded = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "LIKELY FAKE",
                        "confidence": 0.80,
                        "key_findings": [
                            "metadata inspection ran cleanly.",
                            "Invented tampering metric 0.997 proves forgery.",
                        ],
                        "tools_used": ["metadata"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": ["Review original file."],
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [turn1_resp, turn2_ungrounded, turn3_still_ungrounded]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test-key"),
        patch("core.agent.ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        patch("core.agent.ANTHROPIC_MODEL_FAST", "claude-haiku-4-5-20251001"),
        patch("core.agent.OUTPUTS_DIR", tmp_path),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_detective_agent(ctx, language="en")

    # Initial tool loop (2 calls) + 1 correction call = 3 total
    assert mock_client.messages.create.call_count == 3
    assert mock_client.messages.create.call_args_list[2].kwargs["model"] == "claude-haiku-4-5-20251001"

    joined_findings = "\n".join(res["agent_output"]["key_findings"])
    assert "0.997" not in joined_findings
    assert "1 findings removed: not supported by tool output" in res["agent_output"]["key_findings"]
    assert res["grounding"]["retried"] is True
    assert res["grounding"]["dropped_count"] == 1


def test_agent_fast_correction_falls_back_to_main_model_on_error(
    sample_image_path: Path, tmp_path: Path
) -> None:
    ctx = route_media(sample_image_path)

    turn1_resp = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="inspect_metadata", input={})]
    )
    turn2_ungrounded = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "REAL",
                        "confidence": 0.65,
                        "key_findings": ["metadata score 0.999 was flagged."],
                        "tools_used": ["metadata"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": [],
                    }
                ),
            )
        ]
    )
    turn3_main_fixed = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "REAL",
                        "confidence": 0.65,
                        "key_findings": ["metadata inspection completed cleanly."],
                        "tools_used": ["metadata"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": [],
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [
        turn1_resp,
        turn2_ungrounded,
        RuntimeError("fast model unavailable"),
        turn3_main_fixed,
    ]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test-key"),
        patch("core.agent.ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        patch("core.agent.ANTHROPIC_MODEL_FAST", "claude-haiku-4-5-20251001"),
        patch("core.agent.OUTPUTS_DIR", tmp_path),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_detective_agent(ctx, language="en")

    assert mock_client.messages.create.call_count == 4
    assert mock_client.messages.create.call_args_list[2].kwargs["model"] == "claude-haiku-4-5-20251001"
    assert mock_client.messages.create.call_args_list[3].kwargs["model"] == "claude-sonnet-4-20250514"
    assert res["grounding"]["ok"] is True
    assert res["grounding"]["correction_model"] == "claude-sonnet-4-20250514"


def test_agent_invalid_json_is_retried_once(sample_image_path: Path, tmp_path: Path) -> None:
    ctx = route_media(sample_image_path)

    turn1_resp = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="inspect_metadata", input={})]
    )
    turn2_invalid_json = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Not JSON yet: metadata looked okay.")]
    )
    turn3_valid_json = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "verdict": "REAL",
                        "confidence": 0.70,
                        "key_findings": ["metadata check completed cleanly."],
                        "tools_used": ["metadata"],
                        "tools_skipped": [],
                        "disagreements": [],
                        "recommendations": [],
                    }
                ),
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [turn1_resp, turn2_invalid_json, turn3_valid_json]

    with (
        patch("core.agent.ANTHROPIC_API_KEY", "sk-ant-test-key"),
        patch("core.agent.OUTPUTS_DIR", tmp_path),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_detective_agent(ctx, language="en")

    assert mock_client.messages.create.call_count == 3
    assert res["agent_mode"].startswith("claude-agent")
    assert res["grounding"]["ok"] is True


def test_agent_no_api_key_falls_back_cleanly(sample_image_path: Path, tmp_path: Path) -> None:
    ctx = route_media(sample_image_path)
    with (
        patch("core.agent.ANTHROPIC_API_KEY", ""),
        patch("core.agent.OUTPUTS_DIR", tmp_path),
    ):
        res = run_detective_agent(ctx, language="en")

    assert res["agent_mode"] == "deterministic-fallback"
    assert Path(res["trace_path"]).exists()
    trace_data = json.loads(Path(res["trace_path"]).read_text(encoding="utf-8"))
    assert trace_data["messages"] == []
    assert len(trace_data["tool_calls"]) >= 1
    assert "grounding_report" in trace_data


