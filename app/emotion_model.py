"""Обёртка над обученной CNN: загрузка, предобработка лица и предсказание вероятностей."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .config import EMOTIONS
from .errors import AppError, InferenceError, ModelUnavailableError


def preprocess_face(gray_face: np.ndarray, size: int = 48) -> np.ndarray:
    """Лицо в оттенках серого -> (size, size, 1), float32 в диапазоне [0, 1].

    Те же шаги, что при обучении: режим L, размер 48×48, деление на 255.
    """
    image = Image.fromarray(gray_face).resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels.reshape(size, size, 1)


def load_keras_model(path: Path):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


class EmotionClassifier:
    def __init__(self, model_path: str | Path, input_size: int = 48, loader: Callable[[Path], object] | None = None):
        self._path = Path(model_path)
        self._size = input_size
        self._loader = loader or load_keras_model
        self._model = None
        self._last_error: str | None = None
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path:
        return self._path

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self._path.is_file():
                self._last_error = f"Файл модели не найден: {self._path}"
                raise ModelUnavailableError(
                    self._last_error,
                    hint="Скопируйте selected_model.keras из experiment_results в папку models "
                    "или укажите путь: python run_app.py --model путь/к/модели.keras",
                )
            try:
                model = self._loader(self._path)
            except AppError:
                raise
            except ImportError as exc:
                self._last_error = "Не установлен TensorFlow."
                raise ModelUnavailableError(
                    self._last_error, hint="Выполните: pip install -r requirements.txt"
                ) from exc
            except Exception as exc:
                self._last_error = f"Не удалось загрузить модель: {exc}"
                raise ModelUnavailableError(
                    "Не удалось загрузить модель.",
                    hint="Проверьте, что установлен TensorFlow 2.16 или новее (Keras 3) "
                    f"и файл не повреждён. Детали: {exc}",
                ) from exc
            self._validate(model)
            self._model = model
            self._last_error = None

    def _validate(self, model) -> None:
        input_shape = getattr(model, "input_shape", None)
        output_shape = getattr(model, "output_shape", None)
        try:
            input_ok = tuple(input_shape[1:]) == (self._size, self._size, 1)
            output_ok = int(output_shape[-1]) == len(EMOTIONS)
        except (TypeError, IndexError, ValueError):
            input_ok = output_ok = False
        if not (input_ok and output_ok):
            self._last_error = f"Несовместимая модель: вход {input_shape}, выход {output_shape}."
            raise ModelUnavailableError(
                self._last_error,
                hint=f"Нужна модель с входом ({self._size}, {self._size}, 1) и {len(EMOTIONS)} выходами.",
            )

    def predict(self, faces: np.ndarray) -> np.ndarray:
        """Пакет лиц (N, 48, 48, 1) -> вероятности классов (N, 7)."""
        self.ensure_loaded()
        batch = np.asarray(faces, dtype=np.float32)
        if batch.ndim != 4 or batch.shape[1:] != (self._size, self._size, 1):
            raise InferenceError("Лица подготовлены в неверном формате.")
        try:
            with self._lock:
                probabilities = np.asarray(self._model.predict(batch, batch_size=32, verbose=0), dtype=np.float64)
        except Exception as exc:
            raise InferenceError(
                "Не удалось получить предсказание модели.", hint="Попробуйте другое изображение."
            ) from exc
        if probabilities.shape != (len(batch), len(EMOTIONS)):
            raise InferenceError("Модель вернула ответ неожиданной формы.")
        probabilities = np.clip(probabilities, 0.0, None)
        totals = probabilities.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise InferenceError("Модель вернула нулевые вероятности.")
        return probabilities / totals

    def health(self) -> dict:
        if self.is_loaded:
            params = getattr(self._model, "count_params", lambda: None)()
            return {"status": "ready", "file": self._path.name, "parameters": params}
        if not self._path.is_file():
            return {"status": "missing", "file": self._path.name, "message": f"Файл модели не найден: {self._path}"}
        if self._last_error:
            return {"status": "error", "file": self._path.name, "message": self._last_error}
        return {"status": "not_loaded", "file": self._path.name}
