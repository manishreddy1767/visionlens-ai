# 🔍 VisionLens AI

### Intelligent Image and Text Recognition System

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Tesseract](https://img.shields.io/badge/Tesseract-OCR-orange)
![MobileNet](https://img.shields.io/badge/MobileNet-SSD-purple)
![Tests](https://img.shields.io/badge/Testing-Pytest-yellow)

## Overview

VisionLens AI is an artificial intelligence-based image recognition application that combines Optical Character Recognition (OCR) and object detection using pretrained recognition engines.

The system enables users to upload images, extract textual information, identify objects, visualize bounding boxes, analyze confidence scores and export recognition results through an interactive web interface.

The project demonstrates the practical application of computer vision, image preprocessing, deep learning inference and software engineering principles.

## Features

### Text Recognition

- Text extraction using Tesseract OCR.
- Otsu, adaptive thresholding and grayscale preprocessing.
- Word-level confidence analysis.
- Adjustable confidence threshold.
- Bounding box visualization.
- Preprocessed image visualization.
- Extracted text and CSV downloads.

### Object Detection

- Pretrained MobileNet-SSD model.
- Recognition of 20 Pascal VOC object categories.
- Confidence-based prediction filtering.
- Bounding box visualization with class labels.
- Object counting and distribution analysis.
- Cached model loading for efficient inference.
- Annotated image and CSV exports.

### Application Features

- Interactive Streamlit interface.
- Independent recognition thresholds.
- Original and annotated image comparison.
- Processing time measurement.
- Average confidence calculation.
- Support for JPG, JPEG, PNG, BMP and WebP images.
- Automated testing and continuous integration.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and neural network inference |
| Tesseract OCR | Text recognition |
| MobileNet-SSD | Pretrained object detection |
| NumPy | Numerical and image operations |
| Pandas | Recognition result analysis |
| Pillow | Image handling |
| Streamlit | Interactive web application |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |

## System Architecture

The application follows a modular architecture consisting of image acquisition, preprocessing, recognition, confidence filtering, visualization and result export.

```mermaid
flowchart TD
    A[Image Upload] --> B[Recognition Mode]
    B --> C[OCR Preprocessing]
    B --> D[Object Detection Preprocessing]
    C --> E[Tesseract OCR]
    D --> F[MobileNet-SSD]
    E --> G[Confidence Filtering]
    F --> G
    G --> H[Bounding Box Visualization]
    H --> I[Recognition Analytics]
    I --> J[Streamlit Dashboard]
    J --> K[Result Export]
```

## Recognition Pipeline

### OCR Pipeline

1. Load and convert the input image.
2. Apply the selected preprocessing technique.
3. Perform text recognition using Tesseract.
4. Extract word-level confidence scores.
5. Filter predictions below the confidence threshold.
6. Generate bounding boxes and extracted text.
7. Display and export recognition results.

### Object Detection Pipeline

1. Load the pretrained MobileNet-SSD model.
2. Convert the input image into a 300 × 300 input blob.
3. Perform neural network inference.
4. Filter detections based on confidence.
5. Convert predicted bounding boxes into image coordinates.
6. Generate object labels and class counts.
7. Display and export detection results.

## Project Structure

```text
visionlens-ai/
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── ocr.py
│   └── object_detection.py
├── models/
├── samples/
├── benchmarks/
│   └── evaluate.py
├── reports/
│   ├── ocr_benchmark.csv
│   ├── ocr_summary.csv
│   └── detection_benchmark.csv
├── tests/
├── .github/
│   └── workflows/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/manishreddy1767/visionlens-ai.git
cd visionlens-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

Activate on Windows using PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR

Windows:

```powershell
winget install UB-Mannheim.TesseractOCR
```

Ubuntu:

```bash
sudo apt update
sudo apt install tesseract-ocr
```

macOS:

```bash
brew install tesseract
```

Verify the installation:

```bash
tesseract --version
```

The application automatically searches for the Tesseract executable and provides a platform-specific fallback path.

### 5. Configure pretrained model files

Ensure the following files are available inside the `models/` directory:

- `deploy.prototxt`
- `mobilenet_iter_73000.caffemodel`

Model source: https://github.com/chuanqi305/MobileNet-SSD

If the files are missing, obtain them from the original model repository.

## Running the Application

```bash
python -m streamlit run app.py
```

Open the local Streamlit application in your browser:

```text
http://localhost:8501
```

## Usage

1. Select Text Recognition or Object Detection.
2. Configure the confidence threshold.
3. Select an OCR preprocessing method when applicable.
4. Upload an image.
5. Click Run Recognition.
6. Analyze the recognition results.
7. Download the extracted text, CSV data or annotated image.

## Default Configuration

| Parameter | Value |
|---|---|
| OCR confidence threshold | 80% |
| Object detection confidence threshold | 60% |
| Default OCR preprocessing | Otsu |
| Object detection input size | 300 × 300 |
| Supported object categories | 20 |

## Performance Evaluation

The application was evaluated using synthetic OCR samples and real-world object detection images.

### OCR Benchmark

| Preprocessing | CER | WER | Exact Match | Mean Confidence | Mean Latency |
|---|---:|---:|---:|---:|---:|
| Adaptive | 0.769% | 5.0% | 90% | 93.917% | 132 ms |
| Grayscale | 0.769% | 5.0% | 90% | 94.784% | 142 ms |
| Otsu | 0.769% | 5.0% | 90% | 94.983% | 147 ms |

All three preprocessing methods achieved identical error rates on the synthetic benchmark. Otsu achieved the highest average confidence, while adaptive preprocessing provided the lowest average processing latency.

### Object Detection Benchmark

| Confidence Threshold | Animal Image Detections | Traffic Image Detections |
|---|---:|---:|
| 50% | 2 | 6 |
| 60% | 2 | 4 |
| 70% | 2 | 4 |
| 80% | 2 | 1 |
| 90% | 2 | 1 |

The benchmark demonstrates the relationship between confidence thresholds and detection coverage.

A default detection threshold of 60% was selected to retain more potential objects in the tested traffic image.

Warm object detection inference took approximately 15–21 milliseconds in the local test environment.

### Manual Recognition Evaluation

| Test Image | Recognition Mode | Recognized Items | Mean Confidence |
|---|---|---:|---:|
| Receipt | OCR | 44 words | 93.64% |
| Business letter | OCR | 139 words | 94.90% |
| Animals | Object detection | 2 objects | 99.74% |
| Traffic | Object detection | 1 object | 99.87% |

Manual recognition tests were performed using an 80% confidence threshold.

### Reproduce Benchmarks

```bash
python -m benchmarks.evaluate
```

Benchmark results are automatically exported to the `reports/` directory.

## Automated Testing

The project includes 23 automated unit tests covering:

- Image preprocessing.
- OCR functionality.
- Object detection functionality.
- Model loading.
- Confidence filtering.
- Recognition result structures.

Run the tests:

```bash
python -m pytest -v
```

GitHub Actions provides automated continuous integration for the project.

## Limitations

- MobileNet-SSD is restricted to its pretrained object categories.
- OCR performance depends on image quality, text orientation and font clarity.
- Handwritten and heavily distorted text may not be recognized reliably.
- High confidence thresholds can exclude valid objects.
- The evaluation dataset is limited in size.
- Prediction confidence does not represent measured recognition accuracy.
- Object detection precision, recall and mAP require ground-truth annotations.
- Benchmark latency may vary across hardware configurations.

## Future Enhancements

- Integration of modern object detection architectures.
- Multilingual OCR support.
- Handwritten text recognition.
- Real-time webcam object detection.
- Batch image processing.
- GPU-accelerated inference.
- Evaluation using larger annotated datasets.

## Learning Outcomes

This project provided practical experience in:

- Computer vision and image preprocessing.
- Pretrained deep learning model integration.
- Optical Character Recognition.
- Neural network inference.
- Confidence-based prediction filtering.
- Performance benchmarking.
- Modular Python development.
- Automated testing and continuous integration.
- Interactive AI application development.

## Acknowledgements

- OpenCV
- Tesseract OCR
- MobileNet-SSD
- Streamlit
- Pascal VOC

## Author

**Manish Reddy**

B.Tech — Computer Science and Engineering  
Vardhaman College of Engineering

GitHub: https://github.com/manishreddy1767

LinkedIn: https://www.linkedin.com/in/manish-reddy-70ab3b34a/

---

VisionLens AI — Artificial Intelligence Project