"""Integration tests for FastAPI endpoints."""

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def _make_png_bytes(width: int = 40, height: int = 30) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(50, 100, 150)).save(buf, format="PNG")
    return buf.getvalue()


def test_home_and_health() -> None:
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "MLOps Image Processing" in home_res.text

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"


def test_predict_endpoint() -> None:
    img_bytes = _make_png_bytes()
    res = client.post(
        "/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"classes": "Beagle,Pug", "seed": "10"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["filename"] == "test.png"
    assert body["predicted_class"] in {"Beagle", "Pug"}


def test_predict_endpoint_bad_image() -> None:
    res = client.post(
        "/predict",
        files={"file": ("bad.png", b"corrupt", "image/png")},
    )
    assert res.status_code == 400


def test_resize_endpoint() -> None:
    img_bytes = _make_png_bytes(40, 30)
    res = client.post(
        "/resize",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"width": "20", "height": "20"},
    )
    assert res.status_code == 200
    out = Image.open(BytesIO(res.content))
    assert out.size == (20, 20)

    bad_res = client.post(
        "/resize",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"width": "-5", "height": "20"},
    )
    assert bad_res.status_code == 400


def test_preprocess_and_info_endpoints() -> None:
    img_bytes = _make_png_bytes(40, 30)

    for op, param in [("grayscale", "1.0"), ("rotate", "90"), ("brightness", "1.3")]:
        res = client.post(
            "/preprocess",
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"operation": op, "param": param},
        )
        assert res.status_code == 200

    invalid_op = client.post(
        "/preprocess",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"operation": "unknown_filter"},
    )
    assert invalid_op.status_code == 400

    info_res = client.post(
        "/info",
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert info_res.status_code == 200
    assert info_res.json()["width"] == 40

    bad_info = client.post(
        "/info",
        files={"file": ("bad.png", b"corrupt", "image/png")},
    )
    assert bad_info.status_code == 400
