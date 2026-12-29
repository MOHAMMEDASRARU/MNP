"""Unit tests for tools/semantic_inspector.py."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

import config
from core.agent import CLAUDE_TOOL_SCHEMAS, SYSTEM_PROMPT
from core.router import MediaContext, route_media
from tools.base import validate_tool_result
from tools.semantic_inspector import SEMANTIC_PROMPT, run_semantic_inspector


def test_semantic_inspector_registration_and_weight() -> None:
    tool_names = {t["name"] for t in CLAUDE_TOOL_SCHEMAS}
    assert "inspect_semantics" in tool_names
    assert "never alone produce LIKELY FAKE" in SYSTEM_PROMPT
    assert 0.0 < config.TOOL_WEIGHTS["semantic_inspector"] <= 0.35
    assert "Report only what is visibly present. If nothing is wrong, return an empty list. Do not guess whether the image is AI-generated." in SEMANTIC_PROMPT


def test_semantic_inspector_valid_json_pixel_bboxes_and_resizing(
    tmp_path: Path, caplog
) -> None:
    large_img = tmp_path / "large_test.png"
    Image.new("RGB", (2048, 1024), color=(140, 120, 100)).save(large_img)
    ctx = route_media(large_img)
    # route_media caps MAX_IMAGE_SIDE=1024; test original >1024 directly via raw path too
    orig_ctx = MediaContext(
        case_id="DP-SEM-VALID-1",
        original_path=str(large_img),
        filename=large_img.name,
        media_type="image",
        mime_type="image/png",
        sha256="0" * 64,
        file_size_bytes=large_img.stat().st_size,
        width=2048,
        height=1024,
        analysis_image_path=str(large_img),
    )

    resp = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=420, output_tokens=85),
        content=[
            SimpleNamespace(
                type="text",
                text=json.dumps(
                    {
                        "anomalies": [
                            {
                                "category": "hands/fingers",
                                "description": "Left hand shows six fused fingers.",
                                "severity": 0.78,
                                "bbox": [0.25, 0.50, 0.50, 1.00],
                            },
                            {
                                "category": "lighting",
                                "description": "Shadow angle conflicts with key light.",
                                "severity": 0.60,
                                "bbox": None,
                            },
                        ],
                        "anomaly_level": 0.72,
                    }
                ),
            )
        ],
    )
    mock_client = MagicMock()
    mock_client.messages.create.return_value = resp

    caplog.set_level(logging.INFO, logger="deepproof.tools.semantic_inspector")
    with (
        patch("tools.semantic_inspector.config.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_semantic_inspector(orig_ctx)
        # Second call on the same case_id must hit the 1-call/case hard cap
        second = run_semantic_inspector(orig_ctx)

    validate_tool_result(res)
    assert res["tool"] == "semantic_inspector"
    assert res["applicable"] is True
    assert abs(res["fake_score"] - 0.72) < 1e-4
    assert 0.0 < res["confidence"] <= 0.50
    assert len(res["regions"]) == 1
    assert res["regions"][0]["bbox"] == [512, 512, 1024, 1024]
    assert abs(res["regions"][0]["score"] - 0.78) < 1e-4
    assert any("six fused fingers" in e for e in res["evidence"])
    assert "input_tokens=420" in caplog.text and "output_tokens=85" in caplog.text

    # Image passed to Anthropic API must be resized so longest side <= 1024px
    sent_blocks = mock_client.messages.create.call_args.kwargs["messages"][0]["content"]
    img_bytes = base64.standard_b64decode(sent_blocks[0]["source"]["data"])
    with Image.open(io.BytesIO(img_bytes)) as sent_im:
        assert max(sent_im.size) <= 1024

    assert mock_client.messages.create.call_count == 1
    validate_tool_result(second)
    assert second["applicable"] is False


def test_semantic_inspector_malformed_json_returns_inapplicable_without_crash(
    sample_image_path: Path,
) -> None:
    ctx = route_media(sample_image_path)
    bad_resp = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=200, output_tokens=30),
        content=[SimpleNamespace(type="text", text="Here is some prose {broken json")],
    )
    mock_client = MagicMock()
    mock_client.messages.create.return_value = bad_resp

    with (
        patch("tools.semantic_inspector.config.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_semantic_inspector(ctx)

    validate_tool_result(res)
    assert res["tool"] == "semantic_inspector"
    assert res["applicable"] is False
    assert res["error"] is not None


def test_semantic_inspector_no_api_key(sample_image_path: Path) -> None:
    ctx = route_media(sample_image_path)
    with patch("tools.semantic_inspector.config.ANTHROPIC_API_KEY", ""):
        res = run_semantic_inspector(ctx)

    validate_tool_result(res)
    assert res["tool"] == "semantic_inspector"
    assert res["applicable"] is False


def test_semantic_inspector_video_caps_3_frames_in_single_call(tmp_path: Path) -> None:
    frames: list[str] = []
    for idx in range(6):
        p = tmp_path / f"frame_{idx}.png"
        Image.new("RGB", (320, 240), color=(idx * 35, 100, 120)).save(p)
        frames.append(str(p))

    ctx = MediaContext(
        case_id="DP-SEM-VID-1",
        original_path=frames[0],
        filename="sample.mp4",
        media_type="video",
        mime_type="video/mp4",
        sha256="1" * 64,
        file_size_bytes=1024,
        frame_paths=frames,
    )
    empty_resp = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=900, output_tokens=20),
        content=[
            SimpleNamespace(type="text", text=json.dumps({"anomalies": [], "anomaly_level": 0.0}))
        ],
    )
    mock_client = MagicMock()
    mock_client.messages.create.return_value = empty_resp

    with (
        patch("tools.semantic_inspector.config.ANTHROPIC_API_KEY", "sk-ant-test"),
        patch("anthropic.Anthropic", return_value=mock_client),
    ):
        res = run_semantic_inspector(ctx)

    validate_tool_result(res)
    assert res["applicable"] is True
    assert res["fake_score"] == 0.0
    assert res["confidence"] <= 0.50
    assert res["regions"] == []
    assert mock_client.messages.create.call_count == 1
    sent_blocks = mock_client.messages.create.call_args.kwargs["messages"][0]["content"]
    image_blocks = [b for b in sent_blocks if b.get("type") == "image"]
    assert len(image_blocks) == 3

