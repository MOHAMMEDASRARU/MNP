"""Metadata, EXIF, container tag, and C2PA Content Credentials inspection tool."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from core.router import MediaContext
from tools.base import make_tool_result

logger = logging.getLogger("deepproof.tools.metadata")

AI_GENERATOR_SIGNATURES: tuple[str, ...] = (
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "midjourney",
    "dall-e",
    "dall·e",
    "openai",
    "adobe firefly",
    "novelai",
    "invokeai",
    "bing image creator",
    "leonardo.ai",
    "ideogram",
    "flux",
    "runway",
    "sora",
    "kling",
    "pika",
    "luma",
    "heygen",
    "synthesia",
    "d-id",
    "elevenlabs",
    "suno",
    "udio",
    "deepfacelab",
    "facefusion",
    "roop",
    "insightface",
    "wav2lip",
)

EDITING_SOFTWARE_SIGNATURES: tuple[str, ...] = (
    "photoshop",
    "gimp",
    "lightroom",
    "snapseed",
    "facetune",
    "remini",
    "picsart",
    "capcut",
    "premiere",
    "after effects",
    "davinci resolve",
    "canva",
)

C2PA_MARKERS: tuple[bytes, ...] = (
    b"c2pa",
    b"jumb",
    b"c2ma",
    b"c2cs",
    b"http://c2pa.org",
    b"c2pa:manifest",
    b"contentcredentials",
)

CAMERA_EXIF_KEYS: tuple[str, ...] = (
    "Make",
    "Model",
    "LensModel",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
    "DateTimeOriginal",
)


def _read_scan_bytes(file_path: Path, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    """Read file bytes (head + tail if larger than max_bytes) for container/XMP/C2PA inspection."""
    size = file_path.stat().st_size
    if size <= max_bytes:
        return file_path.read_bytes()
    half = max_bytes // 2
    with file_path.open("rb") as fh:
        head = fh.read(half)
        fh.seek(max(0, size - half))
        tail = fh.read(half)
    return head + b"\n" + tail


def _extract_image_metadata(file_path: Path) -> dict[str, Any]:
    """Extract EXIF, PNG text chunks, and XMP string fields from an image."""
    exif_dict: dict[str, str] = {}
    png_info: dict[str, str] = {}

    with Image.open(file_path) as im:
        for k, v in (im.info or {}).items():
            if k in {"icc_profile", "photoshop"}:
                continue
            val_str = str(v)
            if len(val_str) > 300:
                val_str = val_str[:300] + "..."
            png_info[str(k)] = val_str

        raw_exif = im.getexif()
        if raw_exif:
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                val_str = str(value).strip()
                if len(val_str) > 200:
                    val_str = val_str[:200] + "..."
                if val_str:
                    exif_dict[str(tag_name)] = val_str
            # Also read ExifIFD sub-tags (ExposureTime, DateTimeOriginal, LensModel, etc.)
            try:
                exif_ifd = raw_exif.get_ifd(ExifTags.IFD.Exif)
                for tag_id, value in exif_ifd.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    val_str = str(value).strip()
                    if val_str and tag_name not in exif_dict:
                        exif_dict[str(tag_name)] = val_str[:200]
            except Exception:
                pass

    return {"exif": exif_dict, "info": png_info}


def _extract_av_metadata(file_path: Path) -> dict[str, str]:
    """Extract container and stream tags from video/audio via PyAV."""
    tags: dict[str, str] = {}
    try:
        import av

        with av.open(str(file_path)) as container:
            for k, v in (container.metadata or {}).items():
                tags[f"container.{k}"] = str(v)[:200]
            for idx, stream in enumerate(container.streams):
                for k, v in (stream.metadata or {}).items():
                    tags[f"stream{idx}.{k}"] = str(v)[:200]
    except Exception as exc:
        logger.debug("PyAV metadata extraction skipped for %s: %s", file_path.name, exc)
    return tags


def run_metadata_check(ctx: MediaContext) -> dict[str, Any]:
    """Inspect EXIF, PNG chunks, XMP, video/audio container tags, and C2PA markers.

    Args:
        ctx: Routed ``MediaContext`` pointing to original uploaded file.

    Returns:
        Tool-contract dictionary.
    """
    src = Path(ctx.original_path)
    if not src.exists():
        return make_tool_result(
            "metadata",
            applicable=False,
            evidence=["Original media file not found for metadata inspection."],
            error=f"Missing file: {src}",
        )

    evidence: list[str] = [
        f"File SHA-256: {ctx.sha256}",
        f"Container/MIME: {ctx.mime_type} ({ctx.file_size_bytes:,} bytes)",
    ]

    raw_bytes = _read_scan_bytes(src)
    raw_lower = raw_bytes.lower()
    printable_text = re.sub(rb"[^\x20-\x7e]+", b" ", raw_lower).decode("ascii", errors="ignore")

    c2pa_hits = [m.decode("ascii", errors="ignore") for m in C2PA_MARKERS if m in raw_lower]
    has_c2pa = bool(c2pa_hits)

    collected_fields: dict[str, str] = {}
    if ctx.media_type == "image":
        try:
            img_meta = _extract_image_metadata(src)
            collected_fields.update(img_meta["exif"])
            collected_fields.update(img_meta["info"])
        except Exception as exc:
            logger.debug("Image EXIF read issue for %s: %s", src.name, exc)
    elif ctx.media_type in {"video", "audio"}:
        collected_fields.update(_extract_av_metadata(src))

    searchable_corpus = (
        " ".join(f"{k} {v}" for k, v in collected_fields.items()).lower() + " " + printable_text
    )

    ai_matches = sorted({sig for sig in AI_GENERATOR_SIGNATURES if sig in searchable_corpus})
    edit_matches = sorted({sig for sig in EDITING_SOFTWARE_SIGNATURES if sig in searchable_corpus})
    camera_fields = [k for k in CAMERA_EXIF_KEYS if k in collected_fields]

    # Check Stable Diffusion A1111 prompt format in PNG parameters
    if "steps:" in searchable_corpus and ("sampler:" in searchable_corpus or "cfg scale:" in searchable_corpus):
        if "stable diffusion parameters" not in ai_matches:
            ai_matches.append("stable diffusion parameters")

    # Determine calibrated score and confidence from forensic metadata evidence
    fake_score = 0.50
    confidence = 0.25

    if ai_matches:
        fake_score = 0.92
        confidence = 0.88
        evidence.append(
            f"Explicit AI generator metadata signature(s) found: {', '.join(ai_matches)}."
        )
    elif edit_matches and not camera_fields:
        fake_score = 0.62
        confidence = 0.50
        evidence.append(
            f"Post-processing software tag(s) detected without camera EXIF: {', '.join(edit_matches)}."
        )
    elif camera_fields:
        make_model = " ".join(
            part for part in (collected_fields.get("Make", ""), collected_fields.get("Model", "")) if part
        ).strip()
        fake_score = 0.16
        confidence = 0.65 if len(camera_fields) >= 3 else 0.48
        evidence.append(
            f"Camera capture EXIF tags present ({', '.join(camera_fields[:5])})"
            + (f" [{make_model}]" if make_model else "")
            + ". Note: EXIF headers can be forged or copied, so physical/pixel checks still govern."
        )
        if edit_matches:
            fake_score = 0.42
            confidence = 0.45
            evidence.append(f"Also mentions editing software: {', '.join(edit_matches)}.")
    else:
        fake_score = 0.52
        confidence = 0.25
        evidence.append(
            "No camera capture EXIF or generator tags found (common on screenshots and social-media downloads)."
        )

    if has_c2pa:
        evidence.append(
            f"C2PA / Content Credentials marker bytes detected ({', '.join(sorted(set(c2pa_hits)))}); "
            "cryptographic signature chain should be verified against an official C2PA trust store."
        )
        # Check if C2PA explicitly references AI/digital generation
        if "trainedalgorithmicmedia" in searchable_corpus or "digitalcapture" not in searchable_corpus and ai_matches:
            fake_score = max(fake_score, 0.82)
            confidence = max(confidence, 0.72)
    else:
        evidence.append("No C2PA Content Credentials manifest markers detected.")

    if collected_fields:
        sample_pairs = [f"{k}={v}" for k, v in list(collected_fields.items())[:6]]
        evidence.append("Sample metadata tags: " + "; ".join(sample_pairs))

    return make_tool_result(
        "metadata",
        applicable=True,
        fake_score=fake_score,
        confidence=confidence,
        evidence=evidence,
        regions=[],
        heatmap_path=None,
        ood_score=None,
        error=None,
    )

