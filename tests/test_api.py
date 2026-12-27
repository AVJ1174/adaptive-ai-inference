from fastapi.testclient import TestClient
from pathlib import Path
from app.main import app

client = TestClient(app)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = PROJECT_ROOT / "sample.png"


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_prediction():

    with open(SAMPLE_IMAGE, "rb") as image:
        response = client.post(
            "/predict?threshold=0.70",
            files={"file": ("sample.png", image, "image/png")}
        )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 6
    assert result["class_name"] == "Shirt"
    assert result["model_used"] == "Heavyweight"


def test_invalid_image():

    response = client.post(
        "/predict",
        files={"file": ("invalid.txt", b"not an image", "text/plain")}
    )

    assert response.status_code == 400


def test_invalid_threshold():

    with open(SAMPLE_IMAGE, "rb") as image:
        response = client.post(
            "/predict?threshold=1.5",
            files={"file": ("sample.png", image, "image/png")}
        )

    assert response.status_code == 422