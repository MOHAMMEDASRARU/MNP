"""Multilingual PDF forensic screening report builder (English, Tamil, Hindi) using ReportLab."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import httpx
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import FONT_FILES, FONTS_DIR, REPORTS_DIR
from core.i18n import get_template, localize_item_template, normalize_lang_code

logger = logging.getLogger("deepproof.core.report")

_FONTS_REGISTERED = False


def ensure_fonts_registered() -> dict[str, str]:
    """Ensure Noto Sans (EN/TA/HI) fonts exist locally and are registered with ReportLab."""
    global _FONTS_REGISTERED
    font_map = {
        "en": "NotoSans",
        "en-bold": "NotoSansBold",
        "ta": "NotoTamil",
        "hi": "NotoDeva",
    }
    if _FONTS_REGISTERED:
        return font_map

    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    for key, (filename, url) in FONT_FILES.items():
        fpath = FONTS_DIR / filename
        if not fpath.exists() or fpath.stat().st_size < 10_000:
            try:
                resp = httpx.get(url, timeout=25.0, follow_redirects=True)
                if resp.status_code == 200 and len(resp.content) > 10_000:
                    fpath.write_bytes(resp.content)
                    logger.info("Downloaded font %s (%d bytes)", filename, len(resp.content))
            except Exception as exc:
                logger.warning("Failed to download font %s: %s", filename, exc)

        rl_name = font_map[key]
        if fpath.exists() and fpath.stat().st_size > 10_000:
            try:
                pdfmetrics.registerFont(TTFont(rl_name, str(fpath), shapable=True))
            except Exception as exc:
                logger.warning("Could not register font %s: %s", rl_name, exc)
                font_map[key] = "Helvetica"
        else:
            font_map[key] = "Helvetica"

    _FONTS_REGISTERED = True
    return font_map


def _is_tamil(ch: str) -> bool:
    return 0x0B80 <= ord(ch) <= 0x0BFF


def _is_deva(ch: str) -> bool:
    return 0x0900 <= ord(ch) <= 0x097F


def _has_indic_chars(text: str) -> bool:
    return any(_is_tamil(c) or _is_deva(c) for c in text)


def format_multilingual_xml(text: str, *, base_lang: str = "en", bold_latin: bool = False) -> str:
    """Safely tag embedded script runs without splitting Indic words across font tags.

    Important: ReportLab's HarfBuzz shaper (`shaping=1`) corrupts glyphs if a single shaped
    word or punctuation character switches `<font>` inline. Keeping digits and punctuation
    in the paragraph's base Noto Indic font while wrapping only complete whitespace-separated
    Latin tokens prevents tofu boxes and glyph corruption.
    """
    if not text:
        return ""
    raw = str(text)
    registered = set(pdfmetrics.getRegisteredFontNames())
    latin_font = "NotoSansBold" if (bold_latin and "NotoSansBold" in registered) else "NotoSans"
    if latin_font not in registered:
        latin_font = "Helvetica-Bold" if bold_latin else "Helvetica"

    if base_lang == "en" or not _has_indic_chars(raw):
        # Pure Latin or English document: wrap any embedded Tamil/Devanagari spans cleanly
        if not _has_indic_chars(raw):
            safe = escape(raw).replace("\n", "<br/>")
            return f'<font name="{latin_font}">{safe}</font>' if base_lang != "en" else safe

        # Split Indic runs inside English paragraphs
        parts: list[str] = []
        pattern = re.compile(r"([\u0B80-\u0BFF]+|[\u0900-\u097F]+)")
        pos = 0
        for m in pattern.finditer(raw):
            if m.start() > pos:
                seg = escape(raw[pos : m.start()]).replace("\n", "<br/>")
                parts.append(f'<font name="{latin_font}">{seg}</font>')
            tok = m.group(0)
            f = "NotoTamil" if _is_tamil(tok[0]) else "NotoDeva"
            f = f if f in registered else latin_font
            parts.append(f'<font name="{f}">{escape(tok)}</font>')
            pos = m.end()
        if pos < len(raw):
            seg = escape(raw[pos:]).replace("\n", "<br/>")
            parts.append(f'<font name="{latin_font}">{seg}</font>')
        return "".join(parts)

    # Tamil or Hindi paragraph: keep Tamil/Devanagari + spaces + digits + punctuation in base font;
    # wrap only complete Latin-letter tokens (with optional attached ASCII brackets/symbols) in NotoSans.
    latin_token_re = re.compile(r"[(\"'\[{]*[A-Za-z][A-Za-z0-9._:/@+=-]*[)\"'\]}.,:;!?]*")
    out_parts: list[str] = []
    pos = 0
    for m in latin_token_re.finditer(raw):
        if m.start() > pos:
            prefix = raw[pos : m.start()]
            # Ensure whitespace separates Indic glyph from adjacent Latin font tag
            if prefix and not prefix[-1].isspace():
                prefix += " "
            out_parts.append(escape(prefix).replace("\n", "<br/>"))
        tok = m.group(0)
        out_parts.append(f'<font name="{latin_font}">{escape(tok)}</font>')
        pos = m.end()
        if pos < len(raw) and not raw[pos].isspace():
            out_parts.append(" ")
    if pos < len(raw):
        out_parts.append(escape(raw[pos:]).replace("\n", "<br/>"))
    return "".join(out_parts)


def _base_font_for_lang(lang: str) -> str:
    registered = set(pdfmetrics.getRegisteredFontNames())
    code = (lang or "en").strip().lower()
    if code.startswith("ta") and "NotoTamil" in registered:
        return "NotoTamil"
    if code.startswith("hi") and "NotoDeva" in registered:
        return "NotoDeva"
    return "NotoSans" if "NotoSans" in registered else "Helvetica"


def _make_styles(lang: str) -> dict[str, ParagraphStyle]:
    base_font = _base_font_for_lang(lang)
    base_styles = getSampleStyleSheet()
    use_shaping = 1 if lang in {"ta", "hi"} else 0
    return {
        "title": ParagraphStyle(
            "DPTitle",
            parent=base_styles["Heading1"],
            fontName=base_font,
            fontSize=16.5,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=4,
            shaping=use_shaping,
            splitLongWords=0,
        ),
        "subtitle": ParagraphStyle(
            "DPSubtitle",
            parent=base_styles["Normal"],
            fontName=base_font,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=8,
            shaping=use_shaping,
            splitLongWords=0,
        ),
        "h2": ParagraphStyle(
            "DPH2",
            parent=base_styles["Heading2"],
            fontName=base_font,
            fontSize=11.5,
            leading=16.5,
            textColor=colors.HexColor("#1e293b"),
            spaceBefore=10,
            spaceAfter=4,
            shaping=use_shaping,
            splitLongWords=0,
        ),
        "body": ParagraphStyle(
            "DPBody",
            parent=base_styles["Normal"],
            fontName=base_font,
            fontSize=9.3,
            leading=14,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=4,
            shaping=use_shaping,
            splitLongWords=0,
        ),
        "small": ParagraphStyle(
            "DPSmall",
            parent=base_styles["Normal"],
            fontName=base_font,
            fontSize=8.0,
            leading=11.5,
            textColor=colors.HexColor("#334155"),
            shaping=use_shaping,
            splitLongWords=0,
        ),
        "disclaimer": ParagraphStyle(
            "DPDisclaimer",
            parent=base_styles["Normal"],
            fontName=base_font,
            fontSize=8.8,
            leading=13,
            textColor=colors.HexColor("#7c2d12"),
            shaping=use_shaping,
            splitLongWords=0,
        ),
    }


def _safe_rl_image(img_path: str | None, max_w_mm: float = 78.0, max_h_mm: float = 55.0) -> RLImage | None:
    if not img_path:
        return None
    p = Path(img_path)
    if not p.exists():
        return None
    try:
        from PIL import Image as PILImage

        with PILImage.open(p) as im:
            iw, ih = im.size
        if iw <= 0 or ih <= 0:
            return None
        max_w = max_w_mm * mm
        max_h = max_h_mm * mm
        scale = min(max_w / float(iw), max_h / float(ih))
        return RLImage(str(p), width=iw * scale, height=ih * scale)
    except Exception as exc:
        logger.warning("Could not embed image %s in PDF: %s", p, exc)
        return None


def generate_pdf_report(
    analysis: dict[str, Any],
    *,
    language: str | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Build a multilingual forensic screening PDF report in ``en``, ``ta``, or ``hi``.

    Args:
        analysis: Complete analysis result dict returned by ``run_detective_agent``.
        language: Optional language override (``en``, ``ta``, ``hi``).
        output_path: Optional explicit output PDF path.

    Returns:
        Absolute string path of the generated PDF file.
    """
    ensure_fonts_registered()
    lang = (language or analysis.get("language") or "en").strip().lower()
    if lang not in {"en", "ta", "hi"}:
        lang = "en"
    tpl = get_template(lang)
    styles = _make_styles(lang)

    case_info = analysis.get("case", {})
    case_id = str(case_info.get("case_id", "DP-UNKNOWN"))
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(output_path) if output_path else (REPORTS_DIR / f"{case_id}_{lang}.pdf")

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"DeepProof-GenAI Report - {case_id}",
    )

    def _p(text: str, style_key: str = "body", bold_latin: bool = False) -> Paragraph:
        return Paragraph(
            format_multilingual_xml(text, base_lang=lang, bold_latin=bold_latin),
            styles[style_key],
        )

    story: list[Any] = []

    # Header
    story.append(_p(tpl["report_title"], "title", bold_latin=True))
    story.append(_p(tpl["subtitle"], "subtitle"))

    # Disclaimer Box
    disc_table = Table(
        [
            [_p(tpl["disclaimer_title"], "disclaimer", bold_latin=True)],
            [_p(tpl["disclaimer_body"], "disclaimer")],
        ],
        colWidths=[178 * mm],
    )
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff7ed")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#ea580c")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(disc_table)
    story.append(Spacer(1, 5 * mm))

    # Case & Evidence Metadata Table
    story.append(_p(tpl["case_metadata"], "h2", bold_latin=True))
    dims_parts: list[str] = []
    if case_info.get("width") and case_info.get("height"):
        dims_parts.append(f"{case_info['width']}x{case_info['height']} px")
    if case_info.get("duration_sec") is not None:
        dims_parts.append(f"{float(case_info['duration_sec']):.1f}s")
    dims_str = ", ".join(dims_parts) if dims_parts else "N/A"

    meta_rows = [
        [tpl["case_id"], case_id],
        [tpl["timestamp"], timestamp_utc],
        [tpl["filename"], str(case_info.get("filename", "unknown"))],
        [tpl["media_type"], str(case_info.get("media_type", "unknown"))],
        [tpl["dimensions"], dims_str],
        [tpl["sha256"], str(case_info.get("sha256", "N/A"))],
    ]
    meta_table = Table(
        [[_p(k, "small", bold_latin=True), _p(v, "small")] for k, v in meta_rows],
        colWidths=[52 * mm, 126 * mm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 4 * mm))

    # Verdict Banner
    story.append(_p(tpl["verdict_section"], "h2", bold_latin=True))
    verdict = str(analysis.get("verdict", "INCONCLUSIVE"))
    conf_pct = float(analysis.get("confidence_pct", 0.0))
    verdict_display = tpl["verdicts"].get(verdict, verdict)

    bg_color = colors.HexColor("#fffbeb")
    border_color = colors.HexColor("#f59e0b")
    if verdict == "REAL":
        bg_color = colors.HexColor("#ecfdf5")
        border_color = colors.HexColor("#10b981")
    elif verdict == "LIKELY FAKE":
        bg_color = colors.HexColor("#fef2f2")
        border_color = colors.HexColor("#ef4444")

    verdict_rows = [
        [
            _p(f"{tpl['verdict_label']}: {verdict_display}", "body", bold_latin=True),
            _p(f"{tpl['confidence_label']}: {conf_pct:.1f}%", "body", bold_latin=True),
        ]
    ]
    if analysis.get("warnings"):
        raw_warnings = [str(w) for w in analysis["warnings"]]
        if lang in {"ta", "hi"} and normalize_lang_code(analysis.get("language")) != lang:
            raw_warnings = [localize_item_template(w, lang, kind="finding") for w in raw_warnings]
        warn_text = " | ".join(raw_warnings)
        verdict_rows.append([_p(f"{tpl['ood_label']}: {warn_text}", "small"), _p("", "small")])

    v_table = Table(verdict_rows, colWidths=[118 * mm, 60 * mm])
    v_style = [
        ("BACKGROUND", (0, 0), (-1, -1), bg_color),
        ("BOX", (0, 0), (-1, -1), 1.2, border_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    if len(verdict_rows) > 1:
        v_style.append(("SPAN", (0, 1), (1, 1)))
    v_table.setStyle(TableStyle(v_style))
    story.append(v_table)
    story.append(Spacer(1, 4 * mm))

    # Visual Evidence (Thumbnail vs Heatmap)
    story.append(_p(tpl["visual_evidence"], "h2", bold_latin=True))
    thumb_img = _safe_rl_image(case_info.get("thumbnail_path"))
    heat_img = _safe_rl_image(analysis.get("best_heatmap_path"))
    if thumb_img or heat_img:
        vis_table = Table(
            [
                [_p(tpl["original_thumb"], "small", bold_latin=True), _p(tpl["heatmap_overlay"], "small", bold_latin=True)],
                [thumb_img or _p("N/A", "small"), heat_img or _p("N/A", "small")],
            ],
            colWidths=[89 * mm, 89 * mm],
        )
        vis_table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(vis_table)
    else:
        story.append(_p(tpl["no_visual_available"], "body"))
    story.append(Spacer(1, 4 * mm))

    # Plain-Language Findings & Recommendations (localize on demand if generated for a different language)
    findings = list(analysis.get("agent_output", {}).get("key_findings") or [])
    recs = list(analysis.get("agent_output", {}).get("recommendations") or [])
    if lang in {"ta", "hi"} and normalize_lang_code(analysis.get("language")) != lang:
        from core.agent import localize_findings_and_recommendations

        findings, recs, _ = localize_findings_and_recommendations(findings, recs, lang)

    story.append(_p(tpl["key_findings"], "h2", bold_latin=True))
    for item in findings:
        story.append(_p(f"• {item}", "body"))

    # Disagreements
    disagreements = analysis.get("disagreements") or []
    story.append(_p(tpl["disagreements"], "h2", bold_latin=True))
    if disagreements:
        for d in disagreements:
            story.append(_p(f"• {d}", "body"))
    else:
        story.append(_p(tpl["no_disagreements"], "body"))

    # Self-Verification Summary
    verif = analysis.get("verification") or {}
    story.append(_p(tpl["verification_section"], "h2", bold_latin=True))
    counts_text = tpl["verification_counts"].format(
        checked=verif.get("clues_checked", 0),
        confirmed=verif.get("clues_confirmed", 0),
        discarded=verif.get("clues_discarded", 0),
    )
    story.append(_p(counts_text, "body", bold_latin=True))
    if verif.get("details"):
        v_rows = [
            [
                _p(tpl["col_tool"], "small", bold_latin=True),
                _p("BBox", "small", bold_latin=True),
                _p("Base -> Masked", "small", bold_latin=True),
                _p(tpl["col_status"], "small", bold_latin=True),
            ]
        ]
        for d in verif["details"][:10]:
            st_lbl = tpl["clue_verified"] if d["status"] == "VERIFIED" else tpl["clue_discarded"]
            v_rows.append(
                [
                    _p(d["tool"], "small"),
                    _p(str(d["bbox"]), "small"),
                    _p(f"{d['baseline_score']:.2f} -> {d['masked_score']:.2f} (delta={d['delta']:+.2f})", "small"),
                    _p(st_lbl, "small"),
                ]
            )
        vt = Table(v_rows, colWidths=[34 * mm, 38 * mm, 50 * mm, 56 * mm])
        vt.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(vt)
    story.append(Spacer(1, 3 * mm))

    # Tool-by-Tool Table
    story.append(_p(tpl["tool_table_title"], "h2", bold_latin=True))
    t_rows = [
        [
            _p(tpl["col_tool"], "small", bold_latin=True),
            _p(tpl["col_status"], "small", bold_latin=True),
            _p(tpl["col_fake_score"], "small", bold_latin=True),
            _p(tpl["col_confidence"], "small", bold_latin=True),
            _p(tpl["col_summary"], "small", bold_latin=True),
        ]
    ]
    tools_dict = analysis.get("tools") or {}
    for tname, tinfo in tools_dict.items():
        applicable = bool(tinfo.get("applicable"))
        status_txt = tpl["status_used"] if applicable else tpl["status_skipped"]
        f_txt = f"{float(tinfo.get('calibrated_fake_score', tinfo.get('fake_score', 0.0))):.2f}" if applicable else "-"
        c_txt = f"{float(tinfo.get('calibrated_confidence', tinfo.get('confidence', 0.0))):.2f}" if applicable else "-"
        ev = " ".join(tinfo.get("evidence", [])[:2])
        ev = re.sub(r"\b([0-9a-f]{16})[0-9a-f]{16,}\b", r"\1...", ev)
        if len(ev) > 220:
            ev = ev[:217] + "..."
        t_rows.append(
            [
                _p(tname, "small"),
                _p(status_txt, "small"),
                _p(f_txt, "small"),
                _p(c_txt, "small"),
                _p(ev, "small"),
            ]
        )
    tt = Table(t_rows, colWidths=[25 * mm, 33 * mm, 19 * mm, 27 * mm, 74 * mm])
    tt.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(tt)

    # Transcript & Fact-Check (if audio or video had speech)
    transcript = str(analysis.get("transcript") or "").strip()
    claims = analysis.get("factcheck_claims") or []
    if transcript or claims:
        story.append(_p(tpl["transcript_section"], "h2", bold_latin=True))
        if analysis.get("speech_language"):
            story.append(_p(f"{tpl['detected_language']}: {analysis['speech_language']}", "body"))
        if transcript:
            story.append(_p(f"{tpl['transcript_text']}: {transcript[:1200]}", "body"))
        if claims:
            c_rows = [
                [
                    _p(tpl["claim_col"], "small", bold_latin=True),
                    _p(tpl["claim_verdict_col"], "small", bold_latin=True),
                    _p(tpl["claim_source_col"], "small", bold_latin=True),
                ]
            ]
            for cl in claims[:6]:
                srcs = ", ".join(cl.get("sources", [])[:2]) or "N/A"
                c_rows.append(
                    [
                        _p(cl.get("claim", ""), "small"),
                        _p(cl.get("verdict", ""), "small"),
                        _p(srcs, "small"),
                    ]
                )
            ct = Table(c_rows, colWidths=[88 * mm, 32 * mm, 58 * mm])
            ct.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(ct)

    # Recommendations
    if recs:
        story.append(_p(tpl["recommendations_title"], "h2", bold_latin=True))
        for r in recs:
            story.append(_p(f"• {r}", "body"))

    # Limitations & How to Report (India Cybercrime 1930 / cybercrime.gov.in)
    story.append(_p(tpl["limitations_title"], "h2", bold_latin=True))
    story.append(_p(tpl["limitations_body"], "body"))

    rep_table = Table(
        [[_p(tpl["how_to_report_body"], "body")]],
        colWidths=[178 * mm],
    )
    rep_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#2563eb")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                _p(tpl["how_to_report_title"], "h2", bold_latin=True),
                rep_table,
            ]
        )
    )
    story.append(Spacer(1, 5 * mm))
    story.append(_p(tpl["generated_by"], "small"))

    doc.build(story)
    logger.info("Generated PDF report (%s): %s", lang, pdf_path)
    return str(pdf_path)

