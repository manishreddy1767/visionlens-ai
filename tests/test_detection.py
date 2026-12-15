import numpy as np

from src.object_detection import load_model, detect_objects


def sample_image():
    return np.full(
        (480, 640, 3), 255, dtype=np.uint8
    )


def test_model_loading():
    model = load_model()
    assert model is not None


def test_model_caching():
    assert load_model() is load_model()


def test_detection_output():
    result = detect_objects(sample_image())

    assert "objects" in result
    assert "object_count" in result
    assert "class_counts" in result


def test_confidence_filtering():
    result = detect_objects(
        sample_image(), threshold=0.80
    )

    for obj in result["objects"]:
        assert obj["confidence"] >= 80


def test_object_count():
    result = detect_objects(sample_image())

    assert result["object_count"] == len(
        result["objects"]
    )

    assert sum(result["class_counts"].values()) == (
        result["object_count"]
    )


def test_annotated_image():
    image = sample_image()
    result = detect_objects(image)

    assert result["annotated_image"].shape == image.shape


def test_processing_time():
    result = detect_objects(sample_image())
    assert result["processing_time"] > 0


def test_average_confidence():
    result = detect_objects(sample_image())
    assert 0 <= result["average_confidence"] <= 100