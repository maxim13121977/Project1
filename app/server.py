"""Веб-сервер Flask: страница интерфейса и JSON API."""
from __future__ import annotations

import logging

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from . import __version__
from .config import EMOTION_RU, EMOTIONS, GROUP_RU, Settings
from .emotion_model import EmotionClassifier
from .errors import AppError, FileTooLargeError
from .face_detection import FaceDetector
from .service import EmotionService

LOGGER = logging.getLogger(__name__)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
    "style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
}


def create_app(
    settings: Settings | None = None,
    classifier: EmotionClassifier | None = None,
    detector: FaceDetector | None = None,
) -> Flask:
    settings = settings or Settings.from_env()
    classifier = classifier or EmotionClassifier(settings.model_path, settings.input_size)
    service = EmotionService(settings, classifier, detector)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_bytes
    app.json.ensure_ascii = False
    app.extensions["emotion_service"] = service

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            version=__version__,
            emotions=[{"key": key, "label": EMOTION_RU[key]} for key in EMOTIONS],
            groups=GROUP_RU,
        )

    @app.get("/api/health")
    def health():
        payload = service.health()
        ready = payload["model"]["status"] in ("ready", "not_loaded") and payload["detector"]["status"] == "ready"
        payload["status"] = "ok" if ready else "degraded"
        payload["version"] = __version__
        return jsonify(payload)

    @app.post("/api/analyze")
    def analyze():
        data = request.get_data(cache=False)
        mode = request.args.get("mode", "faces")
        sensitivity = request.args.get("sensitivity", "normal")
        return jsonify(service.analyze(data, mode=mode, sensitivity=sensitivity))

    @app.errorhandler(AppError)
    def handle_app_error(error: AppError):
        return jsonify(error.to_dict()), error.status

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_error):
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        error = FileTooLargeError(
            f"Файл больше {limit_mb:.0f} МБ.", hint="Уменьшите изображение или сожмите его."
        )
        return jsonify(error.to_dict()), error.status

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        if request.path.startswith("/api/"):
            payload = {"error": {"code": error.name.lower().replace(" ", "_"), "message": error.description}}
            return jsonify(payload), error.code
        return error

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        LOGGER.exception("Необработанная ошибка")
        payload = {
            "error": {
                "code": "internal_error",
                "message": "Внутренняя ошибка приложения.",
                "hint": "Попробуйте другое изображение или перезапустите приложение.",
            }
        }
        return jsonify(payload), 500

    @app.after_request
    def add_headers(response):
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app
