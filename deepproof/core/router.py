"""Media ingestion router: detects media type, computes SHA-256, extracts frames and audio."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import (
    AUDIO_DIR,
    DEFAULT_VIDEO_FRAMES,
    FRAMES_DIR,
    MAX_IMAGE_SIDE,
    MAX_MEDIA_DURATION_SEC,
    MAX_VIDEO_FRAMES,
    MIN_VIDEO_FRAMES,
    TARGET_AUDIO_SR,
    THUMBNAIL_MAX_SIDE,
)

logger = logging.getLogger("deepproof.core.router")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}


@dataclass
class MediaContext:
    """Normalized media representation passed across all forensic tools and report builders."""

    case_id: str
    original_path: str
    filename: str
    media_type: str  # "image" | "video" | "audio" | "unknown"
    mime_type: str
    sha256: str
    file_size_bytes: int
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    duration_truncated: bool = False
    warnings: list[str] = field(default_factory=list)
    analysis_image_path: str | None = None
    thumbnail_path: str | None = None
    frame_paths: list[str] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)
    audio_path: str | None = None
    has_audio: bool = False
    fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary of this media context."""
        return asdict(self)


def generate_case_id() -> str:
    """Generate a unique case identifier suitable for forensic reports."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"DP-{ts}-{suffix}"


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_ffmpeg_executable() -> str | None:
    """Resolve an executable ffmpeg binary from PATH or imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception as exc:
        logger.warning("imageio-ffmpeg lookup failed: %s", exc)
    return None


def detect_media_type(file_path: Path) -> tuple[str, str]:
    """Detect whether ``file_path`` is image, video, audio, or unknown.

    Combines file magic bytes, MIME guessing, extension checks, and container probing.
    """
    ext = file_path.suffix.lower()
    mime, _ = mimetypes.guess_type(str(file_path))
    mime = mime or "application/octet-stream"

    header = b""
    try:
        with file_path.open("rb") as fh:
            header = fh.read(32)
    except OSError:
        return "unknown", mime

    # Magic-byte detection
    if header.startswith(b"\x89PNG\r\n\x1a\n") or header.startswith(b"\xff\xd8\xff"):
        return "image", mime if mime.startswith("image/") else "image/jpeg"
    if header.startswith(b"BM") or header.startswith(b"GIF8"):
        return "image", mime if mime.startswith("image/") else "image/png"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image", "image/webp"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio", "audio/wav"
    if header.startswith(b"fLaC") or header.startswith(b"OggS") or header.startswith(b"ID3"):
        return "audio", mime if mime.startswith("audio/") else "audio/mpeg"
    if len(header) >= 12 and header[4:8] == b"ftyp" and header[8:12] in (b"M4A ", b"M4B ", b"mp42"):
        return "audio", "audio/mp4"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return "audio", "audio/mpeg"

    if ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
        return "image", mime
    if ext in AUDIO_EXTENSIONS or mime.startswith("audio/"):
        return "audio", mime
    if ext in VIDEO_EXTENSIONS or mime.startswith("video/"):
        return "video", mime

    # Fallback container probe using PyAV or OpenCV
    try:
        with Image.open(file_path) as im:
            im.verify()
        return "image", "image/unknown"
    except Exception:
        pass

    cap = cv2.VideoCapture(str(file_path))
    if cap.isOpened():
        ok, _ = cap.read()
        cap.release()
        if ok:
            return "video", "video/mp4"
    cap.release()

    try:
        import soundfile as sf

        info = sf.info(str(file_path))
        if info.frames > 0:
            return "audio", "audio/wav"
    except Exception:
        pass

    return "unknown", mime


def _save_thumbnail(image_rgb: np.ndarray, out_path: Path) -> str:
    """Save an aspect-preserved thumbnail PNG for UI display and PDF reports."""
    pil = Image.fromarray(image_rgb)
    pil.thumbnail((THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_path, format="PNG")
    return str(out_path)


def _prepare_image(file_path: Path, ctx: MediaContext) -> None:
    """Load, EXIF-orient, resize if oversized, and create thumbnail for an image."""
    with Image.open(file_path) as raw_im:
        oriented = ImageOps.exif_transpose(raw_im).convert("RGB")
        orig_w, orig_h = oriented.size
        ctx.width, ctx.height = orig_w, orig_h

        analysis_dir = FRAMES_DIR / ctx.case_id
        analysis_dir.mkdir(parents=True, exist_ok=True)
        analysis_path = analysis_dir / "analysis_image.png"

        if max(orig_w, orig_h) > MAX_IMAGE_SIDE:
            resized = oriented.copy()
            resized.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
            resized.save(analysis_path, format="PNG")
            ctx.warnings.append(
                f"Large image ({orig_w}x{orig_h}) scaled to {resized.size[0]}x{resized.size[1]} for forensic inference."
            )
        else:
            oriented.save(analysis_path, format="PNG")

        ctx.analysis_image_path = str(analysis_path)
        ctx.thumbnail_path = _save_thumbnail(
            np.asarray(oriented, dtype=np.uint8), analysis_dir / "thumbnail.png"
        )


def extract_audio_16k_mono(
    source_path: str | Path,
    out_wav_path: str | Path,
    max_duration: float = MAX_MEDIA_DURATION_SEC,
) -> tuple[bool, float | None, bool, str | None]:
    """Extract/transcode an audio track from audio or video into 16 kHz mono WAV."""
    return _extract_audio_to_wav(Path(source_path), Path(out_wav_path), max_duration=max_duration)


def _extract_audio_to_wav(
    source_path: Path, out_wav_path: Path, max_duration: float = MAX_MEDIA_DURATION_SEC
) -> tuple[bool, float | None, bool, str | None]:
    """Extract/transcode audio to 16kHz mono WAV capped at ``max_duration``.

    Returns:
        ``(success, duration_sec, was_truncated, warning_msg)``
    """
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_executable()

    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(source_path),
            "-t",
            str(max_duration),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_AUDIO_SR),
            "-acodec",
            "pcm_s16le",
            str(out_wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and out_wav_path.exists() and out_wav_path.stat().st_size > 44:
            return _inspect_wav_duration(source_path, out_wav_path, max_duration, ffmpeg_exe)

    # PyAV fallback (bundled with faster-whisper)
    try:
        import av
        import soundfile as sf

        chunks: list[np.ndarray] = []
        orig_dur: float | None = None
        with av.open(str(source_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return False, None, False, None
            stream = audio_streams[0]
            if stream.duration and stream.time_base:
                orig_dur = float(stream.duration * stream.time_base)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_AUDIO_SR)
            max_samples = int(max_duration * TARGET_AUDIO_SR)
            collected = 0
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1)
                    chunks.append(arr)
                    collected += len(arr)
                    if collected >= max_samples:
                        break
                if collected >= max_samples:
                    break

        if not chunks:
            return False, None, False, None
        audio = np.concatenate(chunks).astype(np.float32)
        truncated = bool(
            (orig_dur is not None and orig_dur > max_duration + 0.5)
            or len(audio) >= int(max_duration * TARGET_AUDIO_SR)
        )
        audio = audio[: int(max_duration * TARGET_AUDIO_SR)]
        sf.write(str(out_wav_path), audio, TARGET_AUDIO_SR, subtype="PCM_16")
        actual_dur = orig_dur if orig_dur is not None else float(len(audio) / TARGET_AUDIO_SR)
        warning = (
            f"Audio exceeds {int(max_duration)}s ({actual_dur:.1f}s); truncated to first {int(max_duration)}s."
            if truncated
            else None
        )
        return True, actual_dur, truncated, warning
    except Exception as exc:
        logger.debug("Audio extraction skipped or failed for %s: %s", source_path.name, exc)
        return False, None, False, None


def _inspect_wav_duration(
    source_path: Path, out_wav_path: Path, max_duration: float, ffmpeg_exe: str
) -> tuple[bool, float | None, bool, str | None]:
    """Inspect original duration via PyAV/soundfile and report truncation if > max_duration."""
    import soundfile as sf

    info = sf.info(str(out_wav_path))
    extracted_dur = float(info.frames / info.samplerate) if info.samplerate else 0.0
    orig_dur = extracted_dur
    try:
        import av

        with av.open(str(source_path)) as container:
            if container.duration:
                orig_dur = float(container.duration / av.time_base)
    except Exception:
        pass

    truncated = orig_dur > max_duration + 0.5
    warning = (
        f"Media duration ({orig_dur:.1f}s) exceeds {int(max_duration)}s limit; "
        f"analyzed first {int(max_duration)}s only."
        if truncated
        else None
    )
    return True, orig_dur, truncated, warning


def _prepare_video(file_path: Path, ctx: MediaContext, num_frames: int) -> None:
    """Sample 8-16 evenly spaced frames (within 60s) and extract audio track from video."""
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {file_path.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or np.isnan(fps) or fps > 240.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ctx.fps = fps
        ctx.width = width or None
        ctx.height = height or None

        duration = (total_frames / fps) if total_frames > 0 else 0.0
        if duration > MAX_MEDIA_DURATION_SEC:
            ctx.duration_truncated = True
            ctx.warnings.append(
                f"Video duration ({duration:.1f}s) exceeds {int(MAX_MEDIA_DURATION_SEC)}s limit; "
                f"analyzing first {int(MAX_MEDIA_DURATION_SEC)}s."
            )
        ctx.duration_sec = round(duration, 3) if duration > 0 else None

        max_allowed_frame = (
            min(total_frames - 1, int(MAX_MEDIA_DURATION_SEC * fps) - 1)
            if total_frames > 0
            else int(MAX_MEDIA_DURATION_SEC * fps)
        )
        max_allowed_frame = max(0, max_allowed_frame)

        target_count = max(MIN_VIDEO_FRAMES, min(MAX_VIDEO_FRAMES, int(num_frames)))
        if total_frames > 0 and total_frames < target_count:
            # Short test clips with fewer raw frames than target_count
            sample_indices = np.linspace(0, max_allowed_frame, total_frames, dtype=int)
        else:
            sample_indices = np.linspace(0, max_allowed_frame, target_count, dtype=int)

        frames_dir = FRAMES_DIR / ctx.case_id
        frames_dir.mkdir(parents=True, exist_ok=True)

        extracted_paths: list[str] = []
        extracted_ts: list[float] = []

        for idx, frame_idx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if ctx.width is None or ctx.height is None:
                ctx.width, ctx.height = w, h
            if max(h, w) > MAX_IMAGE_SIDE:
                scale = MAX_IMAGE_SIDE / float(max(h, w))
                rgb = cv2.resize(
                    rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
                )
            frame_file = frames_dir / f"frame_{idx:02d}.png"
            cv2.imwrite(str(frame_file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            extracted_paths.append(str(frame_file))
            extracted_ts.append(round(float(frame_idx / fps), 4))

        # Fallback sequential read if frame seeking returned empty (e.g. VFR WebM)
        if not extracted_paths:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            seq_frames: list[np.ndarray] = []
            while len(seq_frames) < int(MAX_MEDIA_DURATION_SEC * fps):
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                seq_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if seq_frames:
                pick = np.linspace(0, len(seq_frames) - 1, min(target_count, len(seq_frames)), dtype=int)
                for idx, pos in enumerate(pick):
                    rgb = seq_frames[int(pos)]
                    frame_file = frames_dir / f"frame_{idx:02d}.png"
                    cv2.imwrite(str(frame_file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    extracted_paths.append(str(frame_file))
                    extracted_ts.append(round(float(pos / fps), 4))

        if not extracted_paths:
            raise ValueError(f"Could not decode any frames from video: {file_path.name}")

        ctx.frame_paths = extracted_paths
        ctx.frame_timestamps = extracted_ts
        ctx.analysis_image_path = extracted_paths[0]
        first_rgb = cv2.cvtColor(cv2.imread(extracted_paths[0]), cv2.COLOR_BGR2RGB)
        ctx.thumbnail_path = _save_thumbnail(first_rgb, frames_dir / "thumbnail.png")
    finally:
        cap.release()

    # Extract audio track if present
    wav_path = AUDIO_DIR / f"{ctx.case_id}.wav"
    has_audio, audio_dur, trunc, warn = _extract_audio_to_wav(file_path, wav_path)
    ctx.has_audio = has_audio
    ctx.audio_path = str(wav_path) if has_audio else None
    if ctx.duration_sec is None and audio_dur is not None:
        ctx.duration_sec = round(audio_dur, 3)
    if trunc and not ctx.duration_truncated:
        ctx.duration_truncated = True
    if warn and warn not in ctx.warnings:
        ctx.warnings.append(warn)


def _prepare_audio(file_path: Path, ctx: MediaContext) -> None:
    """Normalize audio file to 16kHz mono WAV capped at 60s."""
    wav_path = AUDIO_DIR / f"{ctx.case_id}.wav"
    ok, dur, trunc, warn = _extract_audio_to_wav(file_path, wav_path)
    if not ok:
        raise ValueError(f"Failed to decode audio file: {file_path.name}")
    ctx.has_audio = True
    ctx.audio_path = str(wav_path)
    ctx.duration_sec = round(dur, 3) if dur is not None else None
    ctx.duration_truncated = trunc
    if warn:
        ctx.warnings.append(warn)


def route_media(
    file_path: str | Path,
    *,
    case_id: str | None = None,
    num_frames: int = DEFAULT_VIDEO_FRAMES,
) -> MediaContext:
    """Ingest an uploaded media file, verify type, hash it, and extract frames/audio.

    Args:
        file_path: Path to image, video, or audio file.
        case_id: Optional caller-supplied case ID.
        num_frames: Target number of evenly sampled video frames (clamped to 8-16).

    Returns:
        Populated ``MediaContext`` ready for forensic tools.
    """
    src = Path(file_path).resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Uploaded file not found: {src}")

    cid = case_id or generate_case_id()
    media_type, mime_type = detect_media_type(src)
    sha256 = compute_sha256(src)
    size_bytes = src.stat().st_size

    ctx = MediaContext(
        case_id=cid,
        original_path=str(src),
        filename=src.name,
        media_type=media_type,
        mime_type=mime_type,
        sha256=sha256,
        file_size_bytes=size_bytes,
    )

    if media_type == "image":
        _prepare_image(src, ctx)
    elif media_type == "video":
        _prepare_video(src, ctx, num_frames=num_frames)
    elif media_type == "audio":
        _prepare_audio(src, ctx)
    else:
        ctx.warnings.append(
            f"Unrecognized media format ({mime_type}); only metadata inspection may apply."
        )

    logger.info(
        "Routed %s [%s] case=%s size=%dB sha256=%s...",
        src.name,
        media_type,
        cid,
        size_bytes,
        sha256[:12],
    )
    return ctx

