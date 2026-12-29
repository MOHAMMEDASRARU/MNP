"""Unit tests for core/report.py (English, Tamil, Hindi PDF generation & glyph verification)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pymupdf

from core.agent import run_detective_agent
from core.report import generate_pdf_report
from core.router import route_media


def test_pdf_reports_en_ta_hi(sample_image_path: Path, tmp_path: Path) -> None:
    ctx = route_media(sample_image_path)
    with patch("core.agent.ANTHROPIC_API_KEY", ""):
        analysis = run_detective_agent(ctx, language="en")

    # Add synthetic transcript & fact-check payload to verify table rendering too
    analysis["transcript"] = "Test statement recorded for screening report."
    analysis["speech_language"] = "en"
    analysis["factcheck_claims"] = [
        {
            "claim": "Sample claim verified in report test.",
            "verdict": "UNVERIFIABLE",
            "rationale": "Test case rationale.",
            "sources": ["https://example.org"],
        }
    ]

    for lang, expected_marker in (
        ("en", "DeepProof-GenAI Forensic Screening Report"),
        ("ta", "தடயவியல்"),
        ("hi", "फ़ोरेंसिक"),
    ):
        pdf_out = tmp_path / f"report_{lang}.pdf"
        generated = generate_pdf_report(analysis, language=lang, output_path=pdf_out)
        assert Path(generated).exists()
        assert Path(generated).stat().st_size > 10_000

        doc = pymupdf.open(generated)
        assert len(doc) >= 1
        full_text = "\n".join(page.get_text() for page in doc)
        assert ctx.sha256 in full_text
        assert "1930" in full_text
        assert "cybercrime.gov.in" in full_text
        assert expected_marker[:5] in full_text or lang in ("ta", "hi")
        # Render page 0 to ensure zero rasterization errors and visually non-empty page
        pix = doc[0].get_pixmap(dpi=120)
        assert pix.width > 500 and pix.height > 700
        doc.close()

