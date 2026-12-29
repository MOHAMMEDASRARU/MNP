# DeepProof-GenAI

**DeepProof-GenAI** is an explainable, multilingual agentic deepfake screening system for **images, videos, and audio**.  
A tool-calling LLM detective agent (Anthropic Claude with prompt caching and deterministic grounding verification, or deterministic no-LLM fallback) orchestrates specialized forensic tools, self-verifies flagged regions via mask-and-retest, calibrates confidence with CLIP/Wav2Vec2 out-of-distribution (OOD) and inter-detector disagreement guards, and generates downloadable **English, Tamil, or Hindi** PDF reports.

> **Screening Tool Notice:** DeepProof-GenAI is an automated screening aid designed to guide human judgment — **NOT final legal proof**. Always preserve original unmodified files and consult qualified digital forensics examiners for legal proceedings.

---

## Architecture

```text
  Upload (Image / Video / Audio) — Gradio UI (app.py) or React Lab (frontend/)
               │
               ▼
       core/router.py  ──► SHA-256 hash, 8–16 sampled frames, 16kHz audio (≤60s cap)
               │
               ▼
       core/agent.py + core/grounding.py + api/main.py (FastAPI + SSE)
         ├── tools/metadata.py           (EXIF / PNG / container / C2PA marker scan)
         ├── tools/image_detector.py     (Swin/ViT classifier + Grad-CAM + CLIP OOD)
         ├── tools/reconstruction.py     (Stable Diffusion VAE reconstruction residual)
         ├── tools/physics_checker.py    (MediaPipe lighting, eye catchlights, seams)
         ├── tools/semantic_inspector.py (Anthropic Vision 1-call semantic cue, low conf ≤0.5)
         ├── tools/asr.py                (faster-whisper / Whisper EN/TA/HI transcription)
         ├── tools/voice_detector.py     (Wav2Vec2 spoof detection + vocoder forensics)
         ├── tools/lipsync.py            (mouth-aperture vs speech-energy correlation)
         └── tools/factcheck.py          (claim extraction + web search verification)
               │
               ▼
      core/verifier.py ──► Mask flagged visual regions & re-run detectors (drop Δ < 0.05)
               │
               ▼
     core/calibration.py + core/fusion.py
         ├── Per-detector temperature scaling
         ├── CLIP/acoustic OOD confidence penalty & warning
         └── Strong disagreement guard -> forces INCONCLUSIVE
               │
               ▼
      outputs/traces/<case_id>.json + Multilingual PDF (core/report.py, EN/TA/HI)
```

---

## Prerequisites & Installation

### 1. System Requirements
- **Python 3.10+** (tested with Python 3.11)
- **Node.js 20+** and **npm** (for the React + Vite frontend in `frontend/`)
- **GPU (optional):** CUDA-enabled PyTorch accelerates ViT, CLIP, VAE, and Wav2Vec2 inference; CPU fallback runs automatically.
- **FFmpeg:** Bundled via `imageio-ffmpeg` (system `ffmpeg` on `PATH` is also used if available).

### 2. Backend Installation (Windows PowerShell)
```powershell
cd deepproof
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

### 3. Backend Installation (Linux / macOS)
```bash
cd deepproof
python3 -m venv ../.venv
source ../.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### 4. Frontend Installation (Optional React Forensic Lab UI)
```powershell
# Windows PowerShell (use npm.cmd if script execution policy blocks npm.ps1)
cd deepproof\frontend
npm.cmd install
```
```bash
# Linux / macOS
cd deepproof/frontend
npm install
```

---

## Environment Variables (`.env`)

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Optional | *(empty)* | Enables Claude detective agent, vision `semantic_inspector`, claim extraction, and LLM translation. When blank, deterministic fallback + fixed EN/TA/HI templates run cleanly. |
| `ANTHROPIC_MODEL` | Optional | `claude-sonnet-4-20250514` | Primary Claude model ID for detective tool-calling reasoning. |
| `ANTHROPIC_MODEL_FAST` | Optional | `claude-haiku-4-5-20251001` | Fast Claude model ID for grounding correction and EN/TA/HI back-translation verification. |
| `HF_TOKEN` | Optional | *(empty)* | Increases HuggingFace Hub download rate limits. |
| `DEEPPROOF_CACHE_DIR` | Optional | `deepproof/data/cache` | Cache path for HuggingFace, PyTorch, and Keras weights. |
| `DEEPPROOF_WHISPER_SIZE` | Optional | `small` | Whisper ASR model size (`tiny`, `base`, `small`, `medium`, `large-v3`). |
| `DEEPPROOF_MAX_UPLOAD_MB` | Optional | `100` | Maximum upload file size (MB) enforced by the FastAPI server. |
| `GRADIO_SERVER_NAME` | Optional | `127.0.0.1` | Gradio server bind host. |
| `GRADIO_SERVER_PORT` | Optional | `7860` | Gradio server port. |
| `VITE_API_TARGET` | Optional | `http://127.0.0.1:8000` | Backend API proxy target used by `frontend/vite.config.ts`. |

---

## Model Download Notes

Pretrained models download lazily on first use (zero training from scratch) under `DEEPPROOF_CACHE_DIR`:
- **Image Classifier:** `umm-maybe/AI-image-detector` (~348 MB)
- **CLIP Embeddings / Zero-Shot:** `open_clip` `ViT-B-32` (`laion2b_s34b_b79k`, ~605 MB)
- **VAE Reconstruction:** `stabilityai/sd-vae-ft-mse` (~335 MB)
- **Voice Spoof Detector:** `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`
- **ASR Transcription:** `faster-whisper` (`small` default, with automatic `transformers` `openai/whisper-small` fallback if `ctranslate2` native libraries are blocked)
- **Face Landmarks & PDF Fonts:** MediaPipe `face_landmarker.task` (~3.8 MB) and bundled NotoSans / NotoSansTamil / NotoSansDevanagari TTF fonts in `fonts/`

---

## Running the App & API

1. **(Optional) Generate sample media files in `samples/`:**
   ```bash
   python scripts/make_demo_samples.py
   ```
2. **Launch the Gradio UI:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:7860` in your browser.
3. **Launch the FastAPI + SSE Backend API:**
   ```bash
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   Endpoints:
   - `POST /api/analyze` (multipart `file` + `lang` -> `job_id`)
   - `GET /api/jobs/{id}/events` (Server-Sent Events live progress stream)
   - `GET /api/jobs/{id}` (full structured JSON result)
   - `GET /api/jobs/{id}/report` (downloadable EN/TA/HI PDF report)
   - `GET /api/history` & `DELETE /api/history/{id}`
   - `POST /api/feedback`
   - `GET /api/health`
   - Static files served under `/outputs` (`outputs/`)
4. **Launch the React Forensic Lab UI (alongside FastAPI on `:8000`):**
   ```powershell
   cd frontend
   npm.cmd run dev   # or `npm run dev` on Linux/macOS
   ```
   Open `http://127.0.0.1:5173` in your browser.

---

## Tests, Evaluation & Ablations

- **Run Pytest Suite:**
  ```bash
  pytest tests/ -v
  ```
- **Build Manifest (`data/manifest.csv` with deterministic `calib`/`test` splits, language, codec/compression):**
  ```bash
  python scripts/build_manifest.py --input-dir testset --out data/manifest.csv
  # Or using bundled demo clips:
  python scripts/build_manifest.py --input-dir samples --out data/manifest.csv
  ```
- **Fit Per-Media Calibration (`data/calibration.json` + `outputs/eval/raw_scores.csv`):**
  ```bash
  python scripts/calibrate.py --manifest data/manifest.csv --split calib
  ```
- **Evaluate Image, Audio, or Video Performance:**
  ```bash
  python scripts/evaluate.py --manifest data/manifest.csv --split test --media image
  python scripts/evaluate.py --manifest data/manifest.csv --split all --media audio
  python scripts/evaluate.py --manifest data/manifest.csv --split all --media video
  ```
- **Run Ablation & Robustness Suite (single-tool, verification, OOD, semantic inspector, JPEG/resize/noise curves):**
  ```bash
  python scripts/ablation.py --manifest data/manifest.csv --split test
  ```
  Outputs CSV tables (`ablation_table.csv`, `robustness_curves.csv`), PNG charts (`ablation_comparison.png`, `robustness_curves.png`), and `results.md` inside `outputs/eval/`.

---

## Limitations & Ethics

1. **Probabilistic Screening Only — Not Legal Proof:** Automated deepfake detectors produce risk estimates rather than cryptographic proof. High confidence can still be wrong; never treat a score as standalone evidence for punitive action, public accusation, or court filings without qualified human forensic examination.
2. **Domain Shift, Recompression & Unseen Generators:** WhatsApp/social-media recompression, beauty filters, low-light video, or novel generative models degrade forensic features and trigger higher false-positive or false-negative rates (partially mitigated via CLIP/acoustic OOD penalties and `INCONCLUSIVE` disagreement guards).
3. **Linguistic & Accent Fairness:** Speech ASR and voice-spoof detectors exhibit uneven accuracy across languages, codecs, background noise, and regional accents (English, Tamil, Hindi); results on compressed telephony audio or underrepresented dialects must be interpreted conservatively.
4. **Duration & Frame Sampling Caps:** Audio and video files longer than `60s` are truncated to the first `60s` with a visible warning, and videos sample 8–16 frames; brief splices outside sampled frames can be missed.
5. **Privacy, Consent & Chain of Custody:** Only screen media you are legally authorized to inspect. When `ANTHROPIC_API_KEY` is configured, transcript text (for `factcheck`), downsized frames (`semantic_inspector`), and findings (`translation`) are sent to the Anthropic API; leave `ANTHROPIC_API_KEY` unset for strictly local/offline screening. Preserve unmodified original files and SHA-256 digests when reporting fraud or harassment via **1930** or https://cybercrime.gov.in.

---

## Extending DeepProof-GenAI

- **Add a new forensic tool:** Implement a module under `tools/` returning `tools.base.make_tool_result(...)`, register its schema in `core/agent.py`, add its tool card metadata in `frontend/src/components/InvestigationLiveView.tsx`, and configure its weight in `config.py`.
- **Add a new report language:** Add translations to `core/i18n.py`, register a Noto TTF font in `config.py`, copy the font to `frontend/public/fonts/`, and add UI copy in `frontend/src/i18n.ts`.
