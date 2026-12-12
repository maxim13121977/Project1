"""Ошибки приложения: у каждой есть HTTP-статус, код, сообщение и подсказка пользователю."""
from __future__ import annotations


class AppError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict:
        payload = {"code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        return {"error": payload}


class EmptyFileError(AppError):
    code = "empty_file"


class FileTooLargeError(AppError):
    status = 413
    code = "file_too_large"


class InvalidImageError(AppError):
    code = "invalid_image"


class ImageSizeError(AppError):
    code = "image_size"


class InvalidParameterError(AppError):
    code = "invalid_parameter"


class ModelUnavailableError(AppError):
    status = 503
    code = "model_unavailable"


class DetectorUnavailableError(AppError):
    status = 503
    code = "detector_unavailable"


class InferenceError(AppError):
    status = 500
    code = "inference_failed"
