from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from io import BytesIO
from pathlib import Path

from src.inference import load_models, adaptive_inference


app = FastAPI(
    title="Adaptive AI Inference Engine",
    version="1.0.0"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

small_model, large_model = load_models(device="cpu")


CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


@app.get("/")
def home():

    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    threshold: float = Query(default=0.70, ge=0.0, le=1.0)
):

    try:
        contents = file.file.read()
        image = Image.open(BytesIO(contents))
        image = transform(image).unsqueeze(0)

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    result = adaptive_inference(
        image,
        small_model,
        large_model,
        threshold=threshold
    )

    result["class_name"] = CLASSES[result["prediction"]]

    return result