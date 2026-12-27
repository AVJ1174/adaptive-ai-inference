import torch
from src.inference import load_models, adaptive_inference

small_model, large_model = load_models()

image = torch.rand(1, 1, 28, 28)


def test_model_output_shape():

    with torch.inference_mode():
        assert small_model(image).shape == (1, 10)
        assert large_model(image).shape == (1, 10)


def test_lightweight_routing():

    result = adaptive_inference(
        image, small_model, large_model, threshold=0.0
    )

    assert result["model_used"] == "Lightweight"


def test_heavyweight_routing():

    with torch.inference_mode():
        confidence = torch.softmax(
            small_model(image), dim=1
        ).max().item()

    assert confidence < 1.0

    result = adaptive_inference(
        image, small_model, large_model, threshold=1.0
    )

    assert result["model_used"] == "Heavyweight"


def test_prediction_range():

    result = adaptive_inference(
        image, small_model, large_model
    )

    assert 0 <= result["prediction"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert result["latency_ms"] >= 0