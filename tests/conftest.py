import io

import numpy as np
import pytest
from PIL import Image

from app.config import EMOTIONS, Settings
from app.face_detection import FaceBox
from app.server import create_app


class FakeClassifier:
    def __init__(self, top="happy", confidence=0.8, fail=None):
        self.top = top
        self.confidence = confidence
        self.fail = fail
        self.calls = 0

    def predict(self, faces):
        self.calls += 1
        if self.fail:
            raise self.fail
        rest = (1 - self.confidence) / (len(EMOTIONS) - 1)
        row = np.full(len(EMOTIONS), rest)
        row[EMOTIONS.index(self.top)] = self.confidence
        return np.tile(row, (len(faces), 1))

    def health(self):
        return {"status": "ready", "file": "fake.keras"}


class FakeDetector:
    def __init__(self, boxes=None):
        self.boxes = boxes if boxes is not None else [FaceBox(10, 10, 60, 60), FaceBox(100, 20, 50, 50)]

    def detect(self, gray, sensitivity="normal"):
        return list(self.boxes)


def make_image(fmt="PNG", size=(200, 150), mode="RGB"):
    rng = np.random.default_rng(0)
    array = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).convert(mode).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(model_path=tmp_path / "m.keras")


@pytest.fixture
def client(settings):
    app = create_app(settings, FakeClassifier(), FakeDetector())
    app.testing = False
    return app.test_client()


@pytest.fixture
def png_bytes():
    return make_image()
