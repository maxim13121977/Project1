"""Поиск лиц на изображении (каскад Хаара из OpenCV) и подготовка области лица."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import Settings
from .errors import DetectorUnavailableError

SENSITIVITY_NEIGHBORS = {"strict": 7, "normal": 5, "loose": 3}
CASCADE_NAME = "haarcascade_frontalface_default.xml"


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


class FaceDetector(Protocol):
    def detect(self, gray: np.ndarray, sensitivity: str = "normal") -> list[FaceBox]:
        ...


def whole_image_box(shape: tuple[int, ...]) -> FaceBox:
    """Режим «изображение — одно лицо»: центральный квадрат кадра, чтобы не искажать пропорции."""
    height, width = shape[:2]
    side = min(height, width)
    return FaceBox((width - side) // 2, (height - side) // 2, side, side)


def crop_face(gray: np.ndarray, box: FaceBox, margin: float) -> np.ndarray:
    """Вырезает область лица с небольшим запасом по краям (FER-2013 — не самые плотные кадры)."""
    height, width = gray.shape[:2]
    pad_x = int(round(box.w * margin))
    pad_y = int(round(box.h * margin))
    x0 = max(0, box.x - pad_x)
    y0 = max(0, box.y - pad_y)
    x1 = min(width, box.x + box.w + pad_x)
    y1 = min(height, box.y + box.h + pad_y)
    return gray[y0:y1, x0:x1]


def default_cascade_path() -> Path | None:
    data = getattr(cv2, "data", None)
    folder = getattr(data, "haarcascades", None)
    if not folder:
        return None
    return Path(folder) / CASCADE_NAME


class HaarFaceDetector:
    def __init__(self, settings: Settings, cascade_path: str | Path | None = None, cascade=None):
        self._settings = settings
        self._lock = threading.Lock()
        if cascade is not None:
            self._cascade = cascade
            return
        path = Path(cascade_path) if cascade_path else default_cascade_path()
        if path is None or not path.is_file():
            raise DetectorUnavailableError(
                "Не найден файл каскада для поиска лиц.",
                hint="Установите opencv-python-headless (pip install -r requirements.txt).",
            )
        loaded = cv2.CascadeClassifier(str(path))
        if loaded.empty():
            raise DetectorUnavailableError(
                "Не удалось загрузить каскад для поиска лиц.",
                hint="Переустановите opencv-python-headless версии 4.x.",
            )
        self._cascade = loaded

    def detect(self, gray: np.ndarray, sensitivity: str = "normal") -> list[FaceBox]:
        height, width = gray.shape[:2]
        scale = min(1.0, self._settings.detection_max_side / max(height, width))
        work = gray
        if scale < 1.0:
            work = cv2.resize(
                gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
            )
        work = cv2.equalizeHist(work)
        min_size = self._settings.min_face_size
        neighbors = SENSITIVITY_NEIGHBORS.get(sensitivity, SENSITIVITY_NEIGHBORS["normal"])
        with self._lock:
            rects = self._cascade.detectMultiScale(
                work, scaleFactor=1.1, minNeighbors=neighbors, minSize=(min_size, min_size)
            )

        boxes: list[FaceBox] = []
        for x, y, w, h in (rects if len(rects) else []):
            x0 = max(0, int(round(x / scale)))
            y0 = max(0, int(round(y / scale)))
            x1 = min(width, int(round((x + w) / scale)))
            y1 = min(height, int(round((y + h) / scale)))
            if x1 > x0 and y1 > y0:
                boxes.append(FaceBox(x0, y0, x1 - x0, y1 - y0))
        boxes.sort(key=lambda box: box.area, reverse=True)
        return boxes[: self._settings.max_faces]
