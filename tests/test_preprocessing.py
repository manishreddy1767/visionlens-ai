import numpy as np

from src.preprocessing import (
    grayscale,
    resize_image,
    remove_noise,
    enhance_contrast,
    otsu_threshold,
    adaptive_threshold,
    preprocess_for_ocr,
    preprocess_for_detection
)


def sample_image():
    return np.random.default_rng(42).integers(
        0, 256, (480, 640, 3), dtype=np.uint8
    )


def test_grayscale():
    result = grayscale(sample_image())
    assert result.ndim == 2


def test_resize():
    result = resize_image(sample_image(), max_width=320)
    assert result.shape == (240, 320, 3)


def test_noise_removal():
    image = sample_image()
    result = remove_noise(image)
    assert result.shape == image.shape


def test_contrast():
    image = grayscale(sample_image())
    result = enhance_contrast(image)
    assert result.shape == image.shape


def test_otsu_threshold():
    result = otsu_threshold(grayscale(sample_image()))
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_threshold():
    result = adaptive_threshold(grayscale(sample_image()))
    assert set(np.unique(result)).issubset({0, 255})


def test_ocr_pipeline():
    result = preprocess_for_ocr(sample_image())
    assert result.ndim == 2
    assert set(np.unique(result)).issubset({0, 255})


def test_detection_pipeline():
    result = preprocess_for_detection(sample_image())
    assert result.shape == (1, 3, 300, 300)