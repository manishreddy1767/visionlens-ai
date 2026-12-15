import cv2
import time

from collections import Counter
from functools import lru_cache

from src.config import (
    MODEL_CONFIG,
    MODEL_WEIGHTS,
    CLASS_NAMES,
    DETECTION_CONFIDENCE_THRESHOLD
)

from src.preprocessing import preprocess_for_detection


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the pretrained MobileNet-SSD model."""

    if not MODEL_CONFIG.exists():
        raise FileNotFoundError(MODEL_CONFIG)

    if not MODEL_WEIGHTS.exists():
        raise FileNotFoundError(MODEL_WEIGHTS)

    return cv2.dnn.readNetFromCaffe(
        str(MODEL_CONFIG),
        str(MODEL_WEIGHTS)
    )


def detect_objects(image, threshold=DETECTION_CONFIDENCE_THRESHOLD):
    """Detect objects with confidence-based filtering."""

    start_time = time.perf_counter()

    net = load_model()

    height, width = image.shape[:2]
    annotated = image.copy()

    blob = preprocess_for_detection(image)

    net.setInput(blob)
    detections = net.forward()

    results = []

    for i in range(detections.shape[2]):

        confidence = float(detections[0, 0, i, 2])

        if confidence < threshold:
            continue

        class_id = int(detections[0, 0, i, 1])

        if not 0 < class_id < len(CLASS_NAMES):
            continue

        label = CLASS_NAMES[class_id]

        box = detections[0, 0, i, 3:7]

        x1 = max(0, int(box[0] * width))
        y1 = max(0, int(box[1] * height))
        x2 = min(width - 1, int(box[2] * width))
        y2 = min(height - 1, int(box[3] * height))

        if x2 <= x1 or y2 <= y1:
            continue

        results.append({
            "label": label,
            "confidence": round(confidence * 100, 2),
            "bounding_box": [x1, y1, x2, y2]
        })

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        caption = f"{label}: {confidence * 100:.1f}%"

        cv2.putText(
            annotated,
            caption,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            2
        )

    counts = dict(
        Counter(item["label"] for item in results)
    )

    average_confidence = (
        sum(item["confidence"] for item in results)
        / len(results)
        if results else 0.0
    )

    return {
        "objects": results,
        "object_count": len(results),
        "class_counts": counts,
        "average_confidence": round(average_confidence, 2),
        "processing_time": round(
            time.perf_counter() - start_time, 4
        ),
        "annotated_image": annotated
    }