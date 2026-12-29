"""Shared face detection and landmark extraction (MediaPipe FaceLandmarker + OpenCV Haar fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np

from config import MEDIAPIPE_FACE_LANDMARKER_PATH, MEDIAPIPE_FACE_LANDMARKER_URL
from tools.base import MODEL_CACHE

logger = logging.getLogger("deepproof.tools.face_utils")


@dataclass
class FaceObservation:
    """Normalized facial geometry extracted from a single RGB image."""

    bbox: list[int]  # [x1, y1, x2, y2]
    left_eye_bbox: list[int]
    right_eye_bbox: list[int]
    mouth_bbox: list[int]
    mouth_aspect_ratio: float
    forehead_pt: tuple[int, int]
    left_cheek_pt: tuple[int, int]
    right_cheek_pt: tuple[int, int]
    chin_pt: tuple[int, int]
    backend: str  # "mediapipe" | "opencv_haar"


def _ensure_landmarker_model() -> bool:
    """Download MediaPipe face_landmarker.task once if missing; return availability."""
    if MEDIAPIPE_FACE_LANDMARKER_PATH.exists() and MEDIAPIPE_FACE_LANDMARKER_PATH.stat().st_size > 100_000:
        return True
    try:
        MEDIAPIPE_FACE_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(MEDIAPIPE_FACE_LANDMARKER_URL, timeout=20.0, follow_redirects=True)
        if resp.status_code == 200 and len(resp.content) > 100_000:
            MEDIAPIPE_FACE_LANDMARKER_PATH.write_bytes(resp.content)
            logger.info("Downloaded MediaPipe FaceLandmarker model (%d bytes).", len(resp.content))
            return True
    except Exception as exc:
        logger.info("MediaPipe FaceLandmarker download unavailable (%s); Haar fallback ready.", exc)
    return False


def _load_mediapipe_landmarker() -> Any | None:
    """Lazy-load MediaPipe FaceLandmarker if model file is available."""
    if not _ensure_landmarker_model():
        return None
    try:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MEDIAPIPE_FACE_LANDMARKER_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
        )
        return vision.FaceLandmarker.create_from_options(options)
    except Exception as exc:
        logger.warning("Failed to initialize MediaPipe FaceLandmarker (%s); using Haar fallback.", exc)
        return None


def _load_haar_cascades() -> tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    """Load OpenCV bundled frontal face and eye Haar cascades."""
    face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"
    return cv2.CascadeClassifier(face_xml), cv2.CascadeClassifier(eye_xml)


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> list[int]:
    """Clamp bounding box cleanly within image bounds."""
    cx1 = max(0, min(w - 2, int(x1)))
    cy1 = max(0, min(h - 2, int(y1)))
    cx2 = max(cx1 + 2, min(w, int(x2)))
    cy2 = max(cy1 + 2, min(h, int(y2)))
    return [cx1, cy1, cx2, cy2]


def _landmarks_box(pts: np.ndarray, indices: list[int], w: int, h: int, pad: float = 0.20) -> list[int]:
    """Compute padded bounding box around specified landmark indices."""
    sub = pts[indices]
    x1, y1 = sub.min(axis=0)
    x2, y2 = sub.max(axis=0)
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    return _clamp_box(
        int(x1 - bw * pad),
        int(y1 - bh * pad),
        int(x2 + bw * pad),
        int(y2 + bh * pad),
        w,
        h,
    )


def detect_primary_face(image_rgb: np.ndarray) -> FaceObservation | None:
    """Detect primary face and facial landmarks in an RGB uint8 image."""
    h, w = image_rgb.shape[:2]

    landmarker = MODEL_CACHE.get_or_load("mediapipe_face_landmarker", _load_mediapipe_landmarker)
    if landmarker is not None:
        try:
            import mediapipe as mp

            mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
            result = landmarker.detect(mp_im)
            if result.face_landmarks:
                lms = result.face_landmarks[0]
                pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

                fx1, fy1 = pts.min(axis=0)
                fx2, fy2 = pts.max(axis=0)
                face_bbox = _clamp_box(int(fx1), int(fy1), int(fx2), int(fy2), w, h)

                left_eye_idx = [33, 133, 159, 145, 160, 144]
                right_eye_idx = [362, 263, 386, 374, 385, 380]
                mouth_idx = [61, 291, 13, 14, 78, 308, 0, 17]

                left_eye_box = _landmarks_box(pts, left_eye_idx, w, h, pad=0.35)
                right_eye_box = _landmarks_box(pts, right_eye_idx, w, h, pad=0.35)
                mouth_box = _landmarks_box(pts, mouth_idx, w, h, pad=0.25)

                mouth_w = float(np.linalg.norm(pts[61] - pts[291])) + 1e-6
                mouth_h = float(np.linalg.norm(pts[13] - pts[14]))
                mar = float(mouth_h / mouth_w)

                def _pt(idx: int) -> tuple[int, int]:
                    return (
                        max(0, min(w - 1, int(round(pts[idx, 0])))),
                        max(0, min(h - 1, int(round(pts[idx, 1])))),
                    )

                return FaceObservation(
                    bbox=face_bbox,
                    left_eye_bbox=left_eye_box,
                    right_eye_bbox=right_eye_box,
                    mouth_bbox=mouth_box,
                    mouth_aspect_ratio=mar,
                    forehead_pt=_pt(10),
                    left_cheek_pt=_pt(234),
                    right_cheek_pt=_pt(454),
                    chin_pt=_pt(152),
                    backend="mediapipe",
                )
        except Exception as exc:
            logger.debug("MediaPipe FaceLandmarker detection issue: %s", exc)

    # OpenCV Haar Cascade fallback
    face_cascade, eye_cascade = MODEL_CACHE.get_or_load("haar_cascades", _load_haar_cascades)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    if len(faces) == 0:
        return None

    # Largest face
    fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
    face_bbox = _clamp_box(fx, fy, fx + fw, fy + fh, w, h)

    # Geometric eye & mouth boxes refined by Haar eye detector when possible
    left_eye_box = _clamp_box(fx + int(0.16 * fw), fy + int(0.24 * fh), fx + int(0.45 * fw), fy + int(0.45 * fh), w, h)
    right_eye_box = _clamp_box(fx + int(0.55 * fw), fy + int(0.24 * fh), fx + int(0.84 * fw), fy + int(0.45 * fh), w, h)

    upper_roi = gray[fy : fy + int(0.55 * fh), fx : fx + fw]
    eyes = eye_cascade.detectMultiScale(upper_roi, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12))
    if len(eyes) >= 2:
        eyes_sorted = sorted(eyes, key=lambda e: e[0])
        ex1, ey1, ew1, eh1 = eyes_sorted[0]
        ex2, ey2, ew2, eh2 = eyes_sorted[-1]
        if ex2 > ex1 + fw * 0.2:
            left_eye_box = _clamp_box(fx + ex1, fy + ey1, fx + ex1 + ew1, fy + ey1 + eh1, w, h)
            right_eye_box = _clamp_box(fx + ex2, fy + ey2, fx + ex2 + ew2, fy + ey2 + eh2, w, h)

    mx1, my1 = fx + int(0.28 * fw), fy + int(0.64 * fh)
    mx2, my2 = fx + int(0.72 * fw), fy + int(0.90 * fh)
    mouth_box = _clamp_box(mx1, my1, mx2, my2, w, h)
    mouth_crop = gray[mouth_box[1] : mouth_box[3], mouth_box[0] : mouth_box[2]]
    if mouth_crop.size > 0:
        # Proxy MAR from dark oral-cavity height fraction in mouth ROI
        dark_frac = float((mouth_crop < np.percentile(mouth_crop, 30)).mean())
        mar = min(0.8, max(0.05, dark_frac * 0.9))
    else:
        mar = 0.15

    return FaceObservation(
        bbox=face_bbox,
        left_eye_bbox=left_eye_box,
        right_eye_bbox=right_eye_box,
        mouth_bbox=mouth_box,
        mouth_aspect_ratio=mar,
        forehead_pt=(fx + fw // 2, fy + int(0.15 * fh)),
        left_cheek_pt=(fx + int(0.22 * fw), fy + int(0.55 * fh)),
        right_cheek_pt=(fx + int(0.78 * fw), fy + int(0.55 * fh)),
        chin_pt=(fx + fw // 2, fy + int(0.92 * fh)),
        backend="opencv_haar",
    )

