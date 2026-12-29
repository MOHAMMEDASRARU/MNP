"""Build dataset manifest CSV (images, video, and audio) with deterministic calib/test splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.router import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS  # noqa: E402

MANIFEST_COLUMNS: tuple[str, ...] = (
    "path",
    "label",
    "media",
    "generator",
    "degraded",
    "split",
    "language",
    "codec",
    "compressed",
)

LOSSY_AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
LOSSLESS_AUDIO_EXTS = {".wav", ".flac"}
LOSSY_IMAGE_EXTS = {".jpg", ".jpeg", ".webp"}
LOSSLESS_IMAGE_EXTS = {".png", ".bmp", ".tif", ".tiff"}


def _detect_media_kind(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    return None


def _deterministic_split(filename: str, calib_pct: int = 30) -> str:
    """Deterministic split from SHA-256 of filename: ``calib`` (~30%) or ``test`` (~70%)."""
    digest = hashlib.sha256(filename.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "calib" if bucket < calib_pct else "test"


def _infer_label_and_generator(rel_parts: tuple[str, ...], stem_lower: str) -> tuple[str, str]:
    """Infer ``(label, generator)`` from ``testset/<group>/...`` folder hierarchy or sample filenames."""
    # Direct file inside root directory (e.g. samples/real_en.wav, samples/tts_hi.wav)
    if len(rel_parts) <= 1:
        if any(tok in stem_lower for tok in ("fake", "spliced", "tts", "spoof", "clone", "synth")):
            gen = "tts" if "tts" in stem_lower else ("spliced" if "spliced" in stem_lower else "synthetic")
            return "fake", gen
        if stem_lower.startswith("real") or "_real_" in stem_lower or "demo_real" in stem_lower:
            return "real", "real"
        if "demo_speech" in stem_lower:
            # demo_speech.wav generated via TTS/synth in make_demo_samples.py
            return "fake", "tts"
        return "real", "real"

    group = rel_parts[0].lower()
    if group in {"image", "images", "audio", "video", "videos"} and len(rel_parts) >= 3:
        group = rel_parts[1].lower()
    if group == "fake" and len(rel_parts) >= 3:
        return "fake", rel_parts[1]

    if group == "real" or group.startswith("real_") or group.startswith("real-") or group == "bonafide":
        return "real", rel_parts[0] if len(rel_parts) >= 2 and rel_parts[0].lower().startswith("real") else group

    return "fake", group


def _infer_language(path: Path, media: str) -> str:
    """Infer spoken/content language code (en/ta/hi/unknown) from path tokens."""
    if media == "image":
        return ""
    tokens = re.split(r"[/\\._\-\s]+", str(path).lower())
    for lang in ("en", "ta", "hi"):
        if lang in tokens:
            return lang
    full = str(path).lower()
    if "tamil" in full:
        return "ta"
    if "hindi" in full:
        return "hi"
    if "english" in full:
        return "en"
    return "en" if media == "video" and "talking" in full else "unknown"


def _infer_codec_and_compressed(path: Path, media: str) -> tuple[str, bool]:
    """Detect codec/format and whether media uses lossy/social compression."""
    ext = path.suffix.lower()
    full_lower = str(path).lower()
    flagged_compressed = any(
        tok in full_lower for tok in ("whatsapp", "compressed", "_degraded", "recompressed", "social")
    )

    if media == "audio":
        codec = ext.lstrip(".") or "unknown"
        if ext in {".wav", ".flac"}:
            try:
                info = sf.info(str(path))
                if info.subtype:
                    codec = str(info.subtype).lower()
            except Exception:
                pass
            return codec, flagged_compressed
        return codec, True

    if media == "image":
        codec = ext.lstrip(".") or "unknown"
        if ext in LOSSY_IMAGE_EXTS:
            return codec, True
        return codec, flagged_compressed

    if media == "video":
        codec = ext.lstrip(".") or "mp4"
        return codec, True

    return ext.lstrip("."), flagged_compressed


def build_manifest_rows(
    input_dir: Path,
    *,
    calib_pct: int = 30,
    media_filter: str = "all",
) -> list[dict[str, str]]:
    """Scan ``input_dir`` recursively and return sorted manifest row dicts."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {input_dir}")

    rows: list[dict[str, str]] = []
    for fpath in sorted(input_dir.rglob("*")):
        if not fpath.is_file():
            continue
        media = _detect_media_kind(fpath)
        if not media:
            continue
        if media_filter != "all" and media != media_filter:
            continue

        rel_to_input = fpath.relative_to(input_dir)
        label, generator = _infer_label_and_generator(rel_to_input.parts, fpath.stem.lower())
        degraded = "_degraded" in fpath.name.lower()
        split = _deterministic_split(fpath.name, calib_pct=calib_pct)
        language = _infer_language(fpath, media)
        codec, compressed = _infer_codec_and_compressed(fpath, media)

        try:
            stored_path = fpath.resolve().relative_to(ROOT_DIR).as_posix()
        except ValueError:
            stored_path = fpath.resolve().as_posix()

        rows.append(
            {
                "path": stored_path,
                "label": label,
                "media": media,
                "generator": generator,
                "degraded": "true" if degraded else "false",
                "split": split,
                "language": language,
                "codec": codec,
                "compressed": "true" if compressed else "false",
            }
        )
    return rows


def write_manifest_csv(rows: list[dict[str, str]], out_path: Path) -> Path:
    """Write manifest rows to CSV with standard header order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan testset/<group>/ (or samples/) folders and build data/manifest.csv."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT_DIR / "testset",
        help="Root dataset directory containing <group>/ subfolders (default: deepproof/testset).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "data" / "manifest.csv",
        help="Output manifest CSV path (default: deepproof/data/manifest.csv).",
    )
    parser.add_argument(
        "--media",
        type=str,
        default="all",
        choices=("all", "image", "video", "audio"),
        help="Optional media filter (default: all).",
    )
    parser.add_argument(
        "--calib-pct",
        type=int,
        default=30,
        help="Percentage allocated deterministically to calib split (default: 30).",
    )
    args = parser.parse_args()

    in_dir = args.input_dir if args.input_dir.is_absolute() else (ROOT_DIR / args.input_dir)
    out_csv = args.out if args.out.is_absolute() else (ROOT_DIR / args.out)

    rows = build_manifest_rows(in_dir, calib_pct=args.calib_pct, media_filter=args.media)
    written = write_manifest_csv(rows, out_csv)

    by_media: dict[str, int] = {}
    by_split: dict[str, int] = {}
    by_label: dict[str, int] = {}
    for r in rows:
        by_media[r["media"]] = by_media.get(r["media"], 0) + 1
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1

    print(f"Manifest written: {written} ({len(rows)} files)")
    print(f"By media : {by_media}")
    print(f"By split : {by_split}")
    print(f"By label : {by_label}")


if __name__ == "__main__":
    main()

