"""Запуск приложения: python run_app.py"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import threading
import webbrowser
from pathlib import Path

from .config import Settings
from .server import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Распознавание эмоций по лицам (локальное приложение).")
    parser.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию только этот компьютер)")
    parser.add_argument("--port", type=int, default=5000, help="порт (по умолчанию 5000)")
    parser.add_argument("--model", type=Path, help="путь к файлу модели .keras")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    if args.model:
        settings = dataclasses.replace(settings, model_path=args.model.expanduser())

    app = create_app(settings)
    service = app.extensions["emotion_service"]

    print(f"Модель: {settings.model_path}")
    try:
        service.classifier.ensure_loaded()
        print("Модель загружена.")
    except Exception as exc:
        message = getattr(exc, "message", str(exc))
        hint = getattr(exc, "hint", None)
        print(f"ВНИМАНИЕ: {message}")
        if hint:
            print(f"Подсказка: {hint}")
        print("Приложение запустится, но распознавание заработает только после исправления.")

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"Откройте в браузере: {url}  (остановить: Ctrl+C)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
    except OSError as exc:
        print(f"Не удалось запустить сервер на {args.host}:{args.port}: {exc}")
        print("Возможно, порт занят. Попробуйте другой: python run_app.py --port 5001")
        return 1
    return 0
