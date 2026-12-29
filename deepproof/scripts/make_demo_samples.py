"""Generate and fetch demo media samples (images, video, and EN/TA/HI real & TTS audio)."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import soundfile as sf
from PIL import Image, PngImagePlugin
from skimage import data as skdata

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402,F401
from config import SAMPLES_DIR  # noqa: E402
from core.router import get_ffmpeg_executable  # noqa: E402


def _stream_fleurs_sample(lang_code: str, out_wav: Path) -> bool:
    """Stream just the first WAV clip from Google FLEURS dev.tar.gz on HuggingFace."""
    if out_wav.exists() and out_wav.stat().st_size > 16_000:
        return True
    url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang_code}/audio/dev.tar.gz"
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=30.0) as resp:
            resp.raise_for_status()

            class _StreamReader(io.RawIOBase):
                def __init__(self, it: Any) -> None:
                    self.it = it
                    self.buf = b""

                def readable(self) -> bool:
                    return True

                def read(self, n: int = -1) -> bytes:
                    while len(self.buf) < n or n < 0:
                        try:
                            self.buf += next(self.it)
                        except StopIteration:
                            break
                        if n >= 0 and len(self.buf) >= n:
                            break
                    if n < 0:
                        out, self.buf = self.buf, b""
                        return out
                    out, self.buf = self.buf[:n], self.buf[n:]
                    return out

            raw = _StreamReader(resp.iter_bytes(65536))
            with tarfile.open(fileobj=raw, mode="r|gz") as tf:
                for member in tf:
                    if member.isfile() and member.name.endswith(".wav") and member.size > 16_000:
                        extracted = tf.extractfile(member)
                        if extracted:
                            out_wav.write_bytes(extracted.read())
                            return True
    except Exception as exc:
        print(f"[WARN] Could not fetch real {lang_code} clip from Fleurs: {exc}")
    return False


def _synthesize_mms_tts(repo_id: str, text: str, out_wav: Path) -> bool:
    """Generate synthetic speech via HuggingFace Meta MMS-TTS (VitsModel)."""
    if out_wav.exists() and out_wav.stat().st_size > 16_000:
        return True
    try:
        import torch
        from transformers import AutoTokenizer, VitsModel

        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        model = VitsModel.from_pretrained(repo_id)
        model.eval()
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform.squeeze(0).cpu().numpy()
        sr = int(getattr(model.config, "sampling_rate", 16000) or 16000)
        sf.write(str(out_wav), waveform.astype(np.float32), sr, subtype="PCM_16")
        return True
    except Exception as exc:
        print(f"[WARN] MMS-TTS ({repo_id}) unavailable: {exc}")
        return False


def _synthesize_spoken_wav(out_wav: Path, text: str) -> bool:
    """Try generating spoken English audio via Windows System.Speech, else harmonic speech bursts."""
    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 0; "
            f"$s.SetOutputToWaveFile('{str(out_wav)}'); "
            f"$s.Speak('{text}'); "
            "$s.Dispose()"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000:
            return True

    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False)
    env = np.maximum(0.0, np.sin(2 * np.pi * 2.4 * t))
    sig = env * (0.35 * np.sin(2 * np.pi * 165 * t) + 0.2 * np.sin(2 * np.pi * 540 * t))
    sf.write(str(out_wav), sig.astype(np.float32), sr, subtype="PCM_16")
    return False


def create_demo_samples(out_dir: Path | None = None) -> dict[str, Path]:
    """Create sample image, spliced/AI-tagged image, EN/TA/HI real & TTS audio, and talking video."""
    target = out_dir or SAMPLES_DIR
    target.mkdir(parents=True, exist_ok=True)

    # 1. Real portrait image (from scikit-image bundled astronaut)
    real_rgb = skdata.astronaut()
    real_img_path = target / "demo_real_portrait.png"
    Image.fromarray(real_rgb).save(real_img_path, format="PNG")

    # 2. Manipulated / spliced + AI-tagged portrait image
    fake_rgb = real_rgb.copy()
    patch = cv2.GaussianBlur(fake_rgb[90:210, 155:275], (17, 17), 0)
    patch = np.clip(patch.astype(np.int16) + np.array([25, -10, -15]), 0, 255).astype(np.uint8)
    fake_rgb[90:210, 155:275] = patch
    ai_meta = PngImagePlugin.PngInfo()
    ai_meta.add_text("Software", "ComfyUI Stable Diffusion FaceFusion")
    ai_meta.add_text("parameters", "portrait swap\nSteps: 25, Sampler: Euler a, CFG scale: 7")
    fake_img_path = target / "demo_fake_spliced.png"
    Image.fromarray(fake_rgb).save(fake_img_path, format="PNG", pnginfo=ai_meta)

    # 3. Spoken English TTS audio sample (used for video muxing too)
    audio_path = target / "demo_speech.wav"
    _synthesize_spoken_wav(
        audio_path,
        "Breaking news: the Eiffel Tower in Paris is 330 meters tall and opened in 1889.",
    )

    # 4. Multilingual real speech clips (English, Tamil, Hindi via Google FLEURS)
    real_en = target / "real_en.wav"
    real_ta = target / "real_ta.wav"
    real_hi = target / "real_hi.wav"
    _stream_fleurs_sample("en_us", real_en)
    _stream_fleurs_sample("ta_in", real_ta)
    _stream_fleurs_sample("hi_in", real_hi)

    # 5. Multilingual synthetic TTS clips (English, Tamil, Hindi via Meta MMS-TTS)
    tts_en = target / "tts_en.wav"
    tts_ta = target / "tts_ta.wav"
    tts_hi = target / "tts_hi.wav"
    if not _synthesize_mms_tts(
        "facebook/mms-tts-eng",
        "The Reserve Bank of India is located in Mumbai and was established in 1935.",
        tts_en,
    ):
        _synthesize_spoken_wav(tts_en, "The Reserve Bank of India was established in 1935.")

    _synthesize_mms_tts(
        "facebook/mms-tts-tam",
        "வணக்கம். ஈபிள் கோபுரம் பாரிஸ் நகரில் உள்ளது. உங்கள் வங்கி கணக்கு விவரம் மற்றும் ஓடிபி எண்ணை உடனடியாக அனுப்பவும்.",
        tts_ta,
    )
    _synthesize_mms_tts(
        "facebook/mms-tts-hin",
        "ताजमहल आगरा शहर में स्थित है। तुरंत अपना ओटीपी और बैंक खाता नंबर भेजें।",
        tts_hi,
    )

    # 6. Talking-face video sample (muxed with ffmpeg)
    video_path = target / "demo_talking_video.mp4"
    ffmpeg = get_ffmpeg_executable()
    if ffmpeg:
        raw_vid = target / "_tmp_raw.mp4"
        bgr = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        fps = 16.0
        audio_data, sr = sf.read(str(audio_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        dur = min(4.0, len(audio_data) / float(sr))
        n_frames = max(16, int(fps * dur))
        writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for i in range(n_frames):
            t_s = i / fps
            idx = min(len(audio_data) - 1, int(t_s * sr))
            win = audio_data[max(0, idx - 400) : min(len(audio_data), idx + 400)]
            rms = float(np.sqrt(np.mean(win**2))) if len(win) else 0.0
            frame = bgr.copy()
            gap = int(2 + min(10.0, rms * 45.0))
            cv2.ellipse(frame, (220, 178), (11, gap), 0, 0, 360, (35, 25, 30), -1)
            writer.write(frame)
        writer.release()

        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(raw_vid),
                "-i",
                str(audio_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw_vid.unlink(missing_ok=True)
        if proc.returncode != 0:
            video_path = raw_vid

    return {
        "real_image": real_img_path,
        "fake_image": fake_img_path,
        "audio": audio_path,
        "real_en": real_en,
        "real_ta": real_ta,
        "real_hi": real_hi,
        "tts_en": tts_en,
        "tts_ta": tts_ta,
        "tts_hi": tts_hi,
        "video": video_path,
    }


if __name__ == "__main__":
    created = create_demo_samples()
    for k, v in created.items():
        sz = v.stat().st_size if v.exists() else 0
        print(f"{k}: {v} (exists={v.exists()}, bytes={sz})")
