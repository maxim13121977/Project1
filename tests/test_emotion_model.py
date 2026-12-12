import numpy as np
import pytest

from app.emotion_model import EmotionClassifier, preprocess_face
from app.errors import InferenceError, ModelUnavailableError


class StubModel:
    input_shape = (None, 48, 48, 1)
    output_shape = (None, 7)

    def __init__(self, output=None, fail=False):
        self.output = output
        self.fail = fail

    def predict(self, batch, batch_size=32, verbose=0):
        if self.fail:
            raise RuntimeError("boom")
        if self.output is not None:
            return self.output
        return np.full((len(batch), 7), 2.0)


def test_preprocess_shape_and_range():
    out = preprocess_face(np.random.randint(0, 255, (90, 70), dtype=np.uint8))
    assert out.shape == (48, 48, 1) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_missing_model_file(tmp_path):
    clf = EmotionClassifier(tmp_path / "none.keras")
    with pytest.raises(ModelUnavailableError):
        clf.ensure_loaded()
    assert clf.health()["status"] == "missing"


def test_incompatible_model(tmp_path):
    path = tmp_path / "m.keras"
    path.write_bytes(b"x")

    class Bad(StubModel):
        output_shape = (None, 5)

    clf = EmotionClassifier(path, loader=lambda p: Bad())
    with pytest.raises(ModelUnavailableError):
        clf.ensure_loaded()


def test_loader_failure(tmp_path):
    path = tmp_path / "m.keras"
    path.write_bytes(b"x")

    def loader(_):
        raise ValueError("corrupt")

    with pytest.raises(ModelUnavailableError):
        EmotionClassifier(path, loader=loader).ensure_loaded()


def test_predict_normalizes(tmp_path):
    path = tmp_path / "m.keras"
    path.write_bytes(b"x")
    clf = EmotionClassifier(path, loader=lambda p: StubModel())
    probs = clf.predict(np.zeros((3, 48, 48, 1), dtype=np.float32))
    assert probs.shape == (3, 7)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert clf.health()["status"] == "ready"


def test_predict_wrong_shape(tmp_path):
    path = tmp_path / "m.keras"
    path.write_bytes(b"x")
    clf = EmotionClassifier(path, loader=lambda p: StubModel())
    with pytest.raises(InferenceError):
        clf.predict(np.zeros((1, 32, 32, 1)))


def test_predict_failure_and_zero_output(tmp_path):
    path = tmp_path / "m.keras"
    path.write_bytes(b"x")
    with pytest.raises(InferenceError):
        EmotionClassifier(path, loader=lambda p: StubModel(fail=True)).predict(np.zeros((1, 48, 48, 1)))
    with pytest.raises(InferenceError):
        EmotionClassifier(path, loader=lambda p: StubModel(output=np.zeros((1, 7)))).predict(np.zeros((1, 48, 48, 1)))
