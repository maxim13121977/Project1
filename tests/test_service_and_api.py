import io

import pytest

from app.errors import InferenceError
from app.face_detection import FaceBox
from app.server import create_app
from tests.conftest import FakeClassifier, FakeDetector, make_image


def post(client, data, query=""):
    return client.post("/api/analyze" + query, data=data, content_type="image/png")


def test_index_and_health(client):
    page = client.get("/")
    assert page.status_code == 200 and "Распознавание эмоций".encode() in page.data
    assert "script-src 'self'" in page.headers["Content-Security-Policy"]
    health = client.get("/api/health").get_json()
    assert health["status"] == "ok" and health["limits"]["max_upload_mb"] == 10


def test_analyze_faces(client, png_bytes):
    response = post(client, png_bytes)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.get_json()
    assert [f["id"] for f in body["faces"]] == [1, 2]
    assert body["faces"][0]["box"]["x"] < body["faces"][1]["box"]["x"]
    face = body["faces"][0]
    assert face["emotion"] == "happy" and face["group"] == "positive"
    assert abs(sum(face["probabilities"].values()) - 1) < 0.01
    assert body["summary"]["faces_count"] == 2
    assert body["summary"]["by_group"]["positive"] == {"count": 2, "share": 100.0}
    assert set(body["timing_ms"]) == {"decode", "detection", "inference", "total"}


def test_analyze_whole(client, png_bytes):
    body = post(client, png_bytes, "?mode=whole").get_json()
    assert len(body["faces"]) == 1 and body["mode"] == "whole"


def test_groups(settings, png_bytes):
    for emotion, group in [("angry", "negative"), ("neutral", "neutral"), ("surprise", "positive")]:
        app = create_app(settings, FakeClassifier(emotion), FakeDetector())
        body = post(app.test_client(), png_bytes).get_json()
        assert body["faces"][0]["group"] == group


def test_uncertain_warning(settings, png_bytes):
    app = create_app(settings, FakeClassifier(confidence=0.3), FakeDetector())
    body = post(app.test_client(), png_bytes).get_json()
    assert body["faces"][0]["uncertain"] is True
    assert any("ненадёжен" in w for w in body["warnings"])


def test_no_faces_is_not_error(settings, png_bytes):
    app = create_app(settings, FakeClassifier(), FakeDetector([]))
    response = post(app.test_client(), png_bytes)
    assert response.status_code == 200
    body = response.get_json()
    assert body["faces"] == [] and body["warnings"] and body["summary"]["faces_count"] == 0


def test_max_faces_warning(settings, png_bytes):
    from dataclasses import replace
    boxes = [FaceBox(i * 10, 0, 40, 40) for i in range(3)]
    app = create_app(replace(settings, max_faces=3), FakeClassifier(), FakeDetector(boxes))
    assert any("самых крупных" in w for w in post(app.test_client(), png_bytes).get_json()["warnings"])


@pytest.mark.parametrize(
    "data,status,code",
    [
        (b"", 400, "empty_file"),
        (b"not an image at all", 400, "invalid_image"),
        (make_image()[:80], 400, "invalid_image"),
        (make_image(size=(10, 10)), 400, "image_size"),
    ],
)
def test_bad_input(client, data, status, code):
    response = post(client, data)
    body = response.get_json()
    assert response.status_code == status
    assert body["error"]["code"] == code and body["error"]["message"]


@pytest.mark.parametrize("query", ["?mode=x", "?sensitivity=extreme"])
def test_bad_params(client, png_bytes, query):
    response = post(client, png_bytes, query)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_parameter"


def test_too_large(settings, png_bytes):
    from dataclasses import replace
    app = create_app(replace(settings, max_upload_bytes=1000), FakeClassifier(), FakeDetector())
    response = post(app.test_client(), png_bytes)
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "file_too_large"


def test_inference_error(settings, png_bytes):
    app = create_app(settings, FakeClassifier(fail=InferenceError("x")), FakeDetector())
    assert post(app.test_client(), png_bytes).status_code == 500


def test_model_missing_is_503(settings, png_bytes):
    app = create_app(settings, detector=FakeDetector())
    response = post(app.test_client(), png_bytes)
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "model_unavailable"
    assert app.test_client().get("/api/health").get_json()["status"] == "degraded"


def test_unexpected_error_hides_details(settings, png_bytes):
    app = create_app(settings, FakeClassifier(fail=RuntimeError("secret path /etc")), FakeDetector())
    app.testing = False
    response = post(app.test_client(), png_bytes)
    assert response.status_code == 500
    assert b"secret" not in response.data and b"Traceback" not in response.data


def test_json_404_405(client):
    assert client.get("/api/nothing").get_json()["error"]["code"] == "not_found"
    assert client.get("/api/analyze").status_code == 405
    assert client.get("/api/analyze").get_json()["error"]
