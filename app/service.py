"""Конвейер обработки: изображение -> лица -> эмоции -> структурированный результат."""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter

import numpy as np

from .config import EMOTION_GROUPS, EMOTION_RU, EMOTIONS, GROUP_RU, GROUPS, Settings
from .emotion_model import EmotionClassifier, preprocess_face
from .errors import InvalidParameterError
from .face_detection import (
    SENSITIVITY_NEIGHBORS,
    FaceBox,
    FaceDetector,
    HaarFaceDetector,
    crop_face,
    whole_image_box,
)
from .image_io import decode_image, to_gray

LOGGER = logging.getLogger(__name__)

MODES = ("faces", "whole")


class EmotionService:
    def __init__(
        self,
        settings: Settings,
        classifier: EmotionClassifier,
        detector: FaceDetector | None = None,
    ):
        self.settings = settings
        self.classifier = classifier
        self._detector = detector
        self._detector_error: str | None = None
        self._detector_lock = threading.Lock()

    def _get_detector(self) -> FaceDetector:
        if self._detector is not None:
            return self._detector
        with self._detector_lock:
            if self._detector is None:
                try:
                    self._detector = HaarFaceDetector(self.settings)
                except Exception as exc:
                    self._detector_error = getattr(exc, "message", str(exc))
                    raise
            return self._detector

    def health(self) -> dict:
        if self._detector is None and self._detector_error is None:
            try:
                self._get_detector()
            except Exception:
                pass
        detector = {"status": "ready"} if self._detector is not None else {
            "status": "unavailable",
            "message": self._detector_error,
        }
        return {
            "model": self.classifier.health(),
            "detector": detector,
            "limits": {
                "max_upload_mb": round(self.settings.max_upload_bytes / (1024 * 1024), 1),
                "min_image_side": self.settings.min_image_side,
                "max_faces": self.settings.max_faces,
            },
        }

    def analyze(self, data: bytes, mode: str = "faces", sensitivity: str = "normal") -> dict:
        if mode not in MODES:
            raise InvalidParameterError(
                f"Неизвестный режим: {mode!r}.", hint="Допустимые значения: faces, whole."
            )
        if sensitivity not in SENSITIVITY_NEIGHBORS:
            raise InvalidParameterError(
                f"Неизвестная чувствительность: {sensitivity!r}.", hint="Допустимые значения: strict, normal, loose."
            )

        started = time.perf_counter()
        rgb = decode_image(data, self.settings)
        gray = to_gray(rgb)
        height, width = gray.shape
        decoded = time.perf_counter()

        if mode == "whole":
            boxes = [whole_image_box(gray.shape)]
        else:
            boxes = self._get_detector().detect(gray, sensitivity)
            boxes = sorted(boxes, key=lambda box: (box.x, box.y))
        detected = time.perf_counter()

        warnings: list[str] = []
        faces: list[dict] = []
        probabilities = np.zeros((0, len(EMOTIONS)))
        if boxes:
            crops = [
                preprocess_face(crop_face(gray, box, self.settings.face_margin), self.settings.input_size)
                for box in boxes
            ]
            probabilities = self.classifier.predict(np.stack(crops))
            faces = [
                self._face_payload(index, box, row)
                for index, (box, row) in enumerate(zip(boxes, probabilities), start=1)
            ]
        else:
            warnings.append(
                "Лица не найдены. Попробуйте режим «Изображение — одно лицо», более мягкую чувствительность "
                "или фото, где лицо крупнее и лучше освещено."
            )
        predicted = time.perf_counter()

        if len(faces) >= self.settings.max_faces:
            warnings.append(f"Показаны {self.settings.max_faces} самых крупных лиц.")
        uncertain = sum(1 for face in faces if face["uncertain"])
        if uncertain:
            warnings.append(
                f"У лиц ({uncertain}) уверенность ниже {round(self.settings.uncertain_threshold * 100)} % — "
                "результат ненадёжен."
            )

        result = {
            "image": {"width": width, "height": height},
            "mode": mode,
            "sensitivity": sensitivity,
            "faces": faces,
            "summary": self._summary(faces, probabilities),
            "warnings": warnings,
            "timing_ms": {
                "decode": _ms(started, decoded),
                "detection": _ms(decoded, detected),
                "inference": _ms(detected, predicted),
                "total": _ms(started, time.perf_counter()),
            },
        }
        LOGGER.info("Обработано: %dx%d, лиц %d, %.1f мс", width, height, len(faces), result["timing_ms"]["total"])
        return result

    def _face_payload(self, index: int, box: FaceBox, row: np.ndarray) -> dict:
        best = int(np.argmax(row))
        emotion = EMOTIONS[best]
        confidence = float(row[best])
        group = EMOTION_GROUPS[emotion]
        return {
            "id": index,
            "box": box.as_dict(),
            "emotion": emotion,
            "emotion_ru": EMOTION_RU[emotion],
            "confidence": round(confidence, 4),
            "group": group,
            "group_ru": GROUP_RU[group],
            "uncertain": confidence < self.settings.uncertain_threshold,
            "probabilities": {name: round(float(value), 4) for name, value in zip(EMOTIONS, row)},
        }

    @staticmethod
    def _summary(faces: list[dict], probabilities: np.ndarray) -> dict:
        total = len(faces)
        emotion_counts = Counter(face["emotion"] for face in faces)
        group_counts = Counter(face["group"] for face in faces)
        mean = probabilities.mean(axis=0) if total else np.zeros(len(EMOTIONS))
        return {
            "faces_count": total,
            "by_emotion": {name: emotion_counts.get(name, 0) for name in EMOTIONS},
            "by_group": {
                group: {
                    "count": group_counts.get(group, 0),
                    "share": round(group_counts.get(group, 0) / total * 100, 1) if total else 0.0,
                }
                for group in GROUPS
            },
            "mean_probabilities": {name: round(float(value), 4) for name, value in zip(EMOTIONS, mean)},
        }


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 1)
