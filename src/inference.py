import torch
import time
from pathlib import Path
from .models import create_small_model, create_large_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def load_models(device="cpu"):

    small_model = create_small_model()
    large_model = create_large_model()

    small_model.load_state_dict(
        torch.load(
            CHECKPOINT_DIR / "small_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    large_model.load_state_dict(
        torch.load(
            CHECKPOINT_DIR / "large_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    small_model.to(device)
    large_model.to(device)

    small_model.eval()
    large_model.eval()

    return small_model, large_model


@torch.inference_mode()
def adaptive_inference(
    image, small_model, large_model, threshold=0.70
):

    start = time.perf_counter()

    # Run the lightweight model
    output = small_model(image)

    probabilities = torch.softmax(output, dim=1)

    confidence, prediction = torch.max(probabilities, dim=1)

    small_confidence = confidence.item()

    # Routing decision
    if small_confidence >= threshold:

        final_prediction = prediction.item()
        final_confidence = small_confidence
        model_used = "Lightweight"

    else:

        output = large_model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

        final_prediction = prediction.item()
        final_confidence = confidence.item()
        model_used = "Heavyweight"

    end = time.perf_counter()

    return {
        "prediction": final_prediction,
        "confidence": final_confidence,
        "small_model_confidence": small_confidence,
        "model_used": model_used,
        "threshold": threshold,
        "latency_ms": (end - start) * 1000
    }