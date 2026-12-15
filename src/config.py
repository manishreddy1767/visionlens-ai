from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUTS_DIR = BASE_DIR / "outputs"

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

MODEL_CONFIG = MODELS_DIR / "deploy.prototxt"
MODEL_WEIGHTS = MODELS_DIR / "mobilenet_iter_73000.caffemodel"

CONFIDENCE_THRESHOLD = 0.80

CLASS_NAMES = [
    "background", "aeroplane", "bicycle", "bird",
    "boat", "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor"
]