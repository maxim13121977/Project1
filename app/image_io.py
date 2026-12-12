"""Чтение и проверка входного изображения. Всё происходит в памяти, на диск ничего не пишется."""
from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .errors import AppError, EmptyFileError, FileTooLargeError, ImageSizeError, InvalidImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}


def _mb(value: int) -> str:
    return f"{value / (1024 * 1024):.0f}"


def decode_image(data: bytes, settings: Settings) -> np.ndarray:
    """Байты файла -> массив RGB uint8 формы (H, W, 3) с учётом ориентации из EXIF."""
    if not data:
        raise EmptyFileError("Файл пустой.", hint="Выберите другой файл с изображением.")
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError(
            f"Файл больше {_mb(settings.max_upload_bytes)} МБ.",
            hint="Уменьшите изображение или сожмите его.",
        )

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise InvalidImageError(
                    "Этот формат не поддерживается.",
                    hint="Используйте JPEG, PNG, BMP или WEBP.",
                )
            width, height = image.size
            _check_size(width, height, settings)
            image = ImageOps.exif_transpose(image)
            rgb = image.convert("RGB")
            return np.array(rgb, dtype=np.uint8)
    except AppError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            "Не удалось прочитать изображение: файл повреждён или это не изображение.",
            hint="Загрузите фотографию в формате JPEG, PNG, BMP или WEBP.",
        ) from exc


def _check_size(width: int, height: int, settings: Settings) -> None:
    if min(width, height) < settings.min_image_side:
        raise ImageSizeError(
            f"Изображение слишком маленькое: {width}×{height} px.",
            hint=f"Минимальный размер стороны — {settings.min_image_side} px.",
        )
    if max(width, height) > settings.max_image_side or width * height > settings.max_image_pixels:
        raise ImageSizeError(
            f"Изображение слишком большое: {width}×{height} px.",
            hint=f"Максимальная сторона — {settings.max_image_side} px, не более "
            f"{settings.max_image_pixels // 1_000_000} млн пикселей.",
        )


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB -> оттенки серого (uint8, форма (H, W)), как режим `L` при подготовке датасета."""
    return np.array(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
