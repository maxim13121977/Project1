import numpy as np

from app.config import Settings
from app.face_detection import FaceBox, HaarFaceDetector, crop_face, whole_image_box


def test_whole_image_box_is_centered_square():
    box = whole_image_box((100, 200))
    assert box.w == box.h == 100 and box.x == 50 and box.y == 0


def test_crop_with_margin_clamped():
    gray = np.zeros((100, 100), dtype=np.uint8)
    crop = crop_face(gray, FaceBox(0, 0, 50, 50), 0.1)
    assert crop.shape[0] <= 100 and crop.shape[1] <= 100 and crop.size > 0


class FakeCascade:
    def __init__(self, found):
        self.found = found
        self.seen = None

    def empty(self):
        return False

    def detectMultiScale(self, image, **kwargs):
        self.seen = (image.shape, kwargs)
        return np.array(self.found, dtype=np.int32).reshape(-1, 4)


def test_haar_scaling_sorting_and_limit(tmp_path):
    settings = Settings(model_path=tmp_path / "m", detection_max_side=500, max_faces=2)
    cascade = FakeCascade([(10, 10, 40, 40), (50, 50, 80, 80), (5, 5, 60, 60)])
    detector = HaarFaceDetector(settings, cascade=cascade)
    boxes = detector.detect(np.zeros((1000, 1000), dtype=np.uint8), "strict")
    assert len(boxes) == 2
    assert boxes[0].area >= boxes[1].area
    assert boxes[0].w == 160
    assert cascade.seen[0] == (500, 500)
    assert cascade.seen[1]["minNeighbors"] == 7


def test_haar_no_faces(tmp_path):
    settings = Settings(model_path=tmp_path / "m")
    detector = HaarFaceDetector(settings, cascade=FakeCascade([]))
    assert detector.detect(np.zeros((100, 100), dtype=np.uint8)) == []
