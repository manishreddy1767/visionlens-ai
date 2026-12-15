import cv2
import numpy as np


def load_image(image_path):
    """Load and validate an image."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    return image


def resize_image(image, max_width=1200):
    """Resize image while maintaining aspect ratio."""
    height, width = image.shape[:2]

    if width <= max_width:
        return image.copy()

    scale = max_width / width

    return cv2.resize(
        image,
        (max_width, int(height * scale)),
        interpolation=cv2.INTER_AREA
    )


def grayscale(image):
    """Convert image to grayscale."""
    if len(image.shape) == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_noise(image):
    """Reduce image noise."""
    return cv2.GaussianBlur(image, (3, 3), 0)


def enhance_contrast(image):
    """Improve local image contrast using CLAHE."""
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def otsu_threshold(image):
    """Apply automatic binary thresholding."""
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def adaptive_threshold(image):
    """Handle uneven lighting conditions."""
    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )


def preprocess_for_ocr(image, method="otsu"):
    """Complete preprocessing pipeline for OCR."""
    image = resize_image(image)
    image = grayscale(image)
    image = remove_noise(image)
    image = enhance_contrast(image)

    if method == "adaptive":
        return adaptive_threshold(image)

    if method == "otsu":
        return otsu_threshold(image)

    if method == "grayscale":
        return image

    raise ValueError(f"Unknown preprocessing method: {method}")


def preprocess_for_detection(image):
    """Prepare image for MobileNet-SSD."""
    return cv2.dnn.blobFromImage(
        image,
        scalefactor=0.007843,
        size=(300, 300),
        mean=(127.5, 127.5, 127.5),
        swapRB=False,
        crop=False
    )