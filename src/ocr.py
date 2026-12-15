import cv2
import pytesseract
import time

from pytesseract import Output
from src.config import TESSERACT_PATH, OCR_CONFIDENCE_THRESHOLD
from src.preprocessing import preprocess_for_ocr

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def recognize_text(
    image,
    threshold=OCR_CONFIDENCE_THRESHOLD,
    method="otsu",
    language="eng"
):
    """Extract text and confidence scores from an image."""

    start_time = time.perf_counter()

    processed = preprocess_for_ocr(image, method)

    data = pytesseract.image_to_data(
        processed,
        lang=language,
        config="--oem 3 --psm 3",
        output_type=Output.DICT
    )

    results = []
    annotated = cv2.cvtColor(
        processed, cv2.COLOR_GRAY2BGR
    )

    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        confidence = float(data["conf"][i]) / 100

        if not text or confidence < threshold:
            continue

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        results.append({
            "text": text,
            "confidence": round(confidence * 100, 2),
            "bounding_box": [x, y, w, h]
        })

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"{confidence * 100:.1f}%",
            (x, max(y - 5, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 128, 0),
            1
        )

    extracted_text = " ".join(
        item["text"] for item in results
    )

    average_confidence = (
        sum(item["confidence"] for item in results)
        / len(results)
        if results else 0.0
    )

    return {
        "text": extracted_text,
        "words": results,
        "word_count": len(results),
        "average_confidence": round(average_confidence, 2),
        "processing_time": round(
            time.perf_counter() - start_time, 4
        ),
        "processed_image": processed,
        "annotated_image": annotated
    }