import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from src.ocr import recognize_text
from src.object_detection import detect_objects
from src.preprocessing import load_image

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def edit_distance(a, b):
    previous = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):
        current = [i]

        for j, y in enumerate(b, 1):
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y)
            ))

        previous = current

    return previous[-1]


def benchmark_ocr():
    texts = [
        "VISIONLENS AI",
        "ARTIFICIAL INTELLIGENCE",
        "MACHINE LEARNING",
        "TEXT RECOGNITION SYSTEM",
        "COMPUTER VISION",
        "PYTHON AND OPENCV",
        "HELLO WORLD",
        "DEEP LEARNING",
        "IMAGE PROCESSING",
        "OBJECT DETECTION"
    ]

    results = []

    for text in texts:
        image = np.full(
            (250, 1200, 3), 255, dtype=np.uint8
        )

        cv2.putText(
            image, text, (30, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8, (0, 0, 0), 3, cv2.LINE_AA
        )

        for method in ["otsu", "adaptive", "grayscale"]:

            result = recognize_text(
                image, method=method
            )

            predicted = result["text"].upper().strip()

            cer = edit_distance(text, predicted) / len(text)

            expected_words = text.split()
            predicted_words = predicted.split()

            wer = edit_distance(
                expected_words, predicted_words
            ) / len(expected_words)

            results.append({
                "expected": text,
                "predicted": predicted,
                "method": method,
                "character_error_rate": round(cer * 100, 2),
                "word_error_rate": round(wer * 100, 2),
                "exact_match": text == predicted,
                "confidence": result["average_confidence"],
                "time_seconds": result["processing_time"]
            })

    df = pd.DataFrame(results)

    df.to_csv(
        REPORTS / "ocr_benchmark.csv",
        index=False
    )

    summary = df.groupby("method").agg({
        "character_error_rate": "mean",
        "word_error_rate": "mean",
        "exact_match": "mean",
        "confidence": "mean",
        "time_seconds": "mean"
    })

    summary["exact_match"] *= 100

    print("\nOCR BENCHMARK RESULTS")
    print(summary.round(3).to_string())

    summary.to_csv(REPORTS / "ocr_summary.csv")


def benchmark_detection():
    results = []

    for path in Path("samples/images").glob("*"):

        if path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".webp"
        ]:
            continue

        image = load_image(path)

        for threshold in [0.50, 0.60, 0.70, 0.80, 0.90]:

            result = detect_objects(
                image, threshold=threshold
            )

            results.append({
                "image": path.name,
                "threshold": threshold,
                "objects_detected": result["object_count"],
                "classes": str(result["class_counts"]),
                "confidence": result["average_confidence"],
                "time_seconds": result["processing_time"]
            })

    df = pd.DataFrame(results)

    df.to_csv(
        REPORTS / "detection_benchmark.csv",
        index=False
    )

    print("\nOBJECT DETECTION BENCHMARK")
    print(df.to_string(index=False))


if __name__ == "__main__":
    benchmark_ocr()
    benchmark_detection()

    print("\nBenchmark reports saved successfully.")