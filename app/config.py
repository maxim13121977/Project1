"""Настройки приложения и справочники классов."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "selected_model.keras"

EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

EMOTION_RU = {
    "angry": "злость",
    "disgust": "отвращение",
    "fear": "страх",
    "happy": "радость",
    "neutral": "нейтральное",
    "sad": "грусть",
    "surprise": "удивление",
}

EMOTION_GROUPS = {
    "happy": "positive",
    "surprise": "positive",
    "neutral": "neutral",
    "angry": "negative",
    "disgust": "negative",
    "fear": "negative",
    "sad": "negative",
}

GROUPS = ("positive", "neutral", "negative")

GROUP_RU = {
    "positive": "положительные",
    "neutral": "нейтральные",
    "negative": "отрицательные",
}


@dataclass(frozen=True)
class Settings:
    model_path: Path = DEFAULT_MODEL_PATH
    input_size: int = 48
    max_upload_bytes: int = 10 * 1024 * 1024
    min_image_side: int = 24
    max_image_side: int = 8000
    max_image_pixels: int = 40_000_000
    detection_max_side: int = 1280
    min_face_size: int = 40
    face_margin: float = 0.10
    max_faces: int = 20
    uncertain_threshold: float = 0.40

    @classmethod
    def from_env(cls) -> "Settings":
        model_path = Path(os.environ.get("EMOTION_MODEL_PATH") or DEFAULT_MODEL_PATH).expanduser()
        try:
            max_mb = float(os.environ.get("MAX_UPLOAD_MB", "10"))
        except ValueError:
            max_mb = 10.0
        if max_mb <= 0:
            max_mb = 10.0
        return cls(model_path=model_path, max_upload_bytes=int(max_mb * 1024 * 1024))
