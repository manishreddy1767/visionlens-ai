import cv2
import numpy as np

from src.ocr import recognize_text


def sample_text_image():
    image = np.full(
        (250, 1000, 3), 255, dtype=np.uint8
    )

    cv2.putText(
        image,
        "HELLO WORLD",
        (50, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        3,
        (0, 0, 0),
        5,
        cv2.LINE_AA
    )

    return image


def test_text_recognition():
    result = recognize_text(sample_text_image())
    assert "HELLO" in result["text"].upper()
    assert "WORLD" in result["text"].upper()


def test_confidence_filtering():
    result = recognize_text(
        sample_text_image(),
        threshold=0.80
    )

    assert result["word_count"] > 0

    for word in result["words"]:
        assert word["confidence"] >= 80


def test_bounding_boxes():
    result = recognize_text(sample_text_image())

    assert result["word_count"] > 0

    for word in result["words"]:
        assert len(word["bounding_box"]) == 4


def test_average_confidence():
    result = recognize_text(sample_text_image())
    assert 0 <= result["average_confidence"] <= 100


def test_processing_time():
    result = recognize_text(sample_text_image())
    assert result["processing_time"] > 0


def test_empty_image():
    image = np.full(
        (300, 600, 3), 255, dtype=np.uint8
    )

    result = recognize_text(image)

    assert result["word_count"] == 0
    assert result["text"] == ""


def test_annotated_image():
    result = recognize_text(sample_text_image())
    assert result["annotated_image"].ndim == 3