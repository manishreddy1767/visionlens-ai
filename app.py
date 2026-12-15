import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from src.ocr import recognize_text
from src.object_detection import detect_objects

from src.config import (
    OCR_CONFIDENCE_THRESHOLD,
    DETECTION_CONFIDENCE_THRESHOLD
)

st.set_page_config(
    page_title="VisionLens AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 VisionLens AI")
st.caption("Intelligent Image and Text Recognition System")

st.sidebar.header("Recognition Settings")

mode = st.sidebar.radio(
    "Recognition Mode",
    ["Text Recognition (OCR)", "Object Detection"]
)

is_ocr = mode == "Text Recognition (OCR)"

default_threshold = (
    OCR_CONFIDENCE_THRESHOLD
    if is_ocr
    else DETECTION_CONFIDENCE_THRESHOLD
)

threshold = st.sidebar.slider(
    "Confidence Threshold (%)",
    min_value=0,
    max_value=100,
    value=round(default_threshold * 100),
    step=5,
    key="ocr_threshold" if is_ocr else "detection_threshold"
) / 100

method = "otsu"

if mode == "Text Recognition (OCR)":
    method = st.sidebar.selectbox(
        "Preprocessing Method",
        ["otsu", "adaptive", "grayscale"]
    )

st.sidebar.divider()
st.sidebar.info(
    "Powered by OpenCV, Tesseract OCR and MobileNet-SSD."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file is not None:

    try:
        pil_image = Image.open(uploaded_file).convert("RGB")

        image = cv2.cvtColor(
            np.array(pil_image),
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Input Image")
        st.image(pil_image, width=500)

        if st.button(
            "Run Recognition",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                if mode == "Text Recognition (OCR)":
                    result = recognize_text(
                        image,
                        threshold=threshold,
                        method=method
                    )
                else:
                    result = detect_objects(
                        image,
                        threshold=threshold
                    )

            st.session_state["recognition_result"] = result
            st.session_state["recognition_mode"] = mode
            st.session_state["input_image"] = uploaded_file.getvalue()
            st.session_state["settings"] = (threshold, method)

        result = st.session_state.get("recognition_result")

        valid_result = (
            result is not None
            and st.session_state.get("recognition_mode") == mode
            and st.session_state.get("input_image") == uploaded_file.getvalue()
            and st.session_state.get("settings") == (threshold, method)
        )

        if valid_result:

            st.divider()
            st.subheader("Recognition Results")

            col1, col2, col3 = st.columns(3)

            is_ocr = mode == "Text Recognition (OCR)"

            count = (
                result["word_count"]
                if is_ocr
                else result["object_count"]
            )

            col1.metric(
                "Words Recognized" if is_ocr else "Objects Detected",
                count
            )

            col2.metric(
                "Average Confidence",
                f"{result['average_confidence']:.2f}%"
            )

            col3.metric(
                "Processing Time",
                f"{result['processing_time']:.3f}s"
            )

            left, right = st.columns(2)

            with left:
                st.subheader("Original Image")
                st.image(pil_image, use_container_width=True)

            with right:
                st.subheader("Annotated Result")

                annotated = cv2.cvtColor(
                    result["annotated_image"],
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    annotated,
                    use_container_width=True
                )

            if count == 0:
                st.warning(
                    "No results met the selected confidence threshold."
                )

            if is_ocr:

                st.subheader("Extracted Text")

                st.text_area(
                    "Recognized content",
                    value=result["text"],
                    height=180
                )

                st.download_button(
                    "Download Extracted Text",
                    data=result["text"],
                    file_name="recognized_text.txt",
                    mime="text/plain"
                )

                st.subheader("Word-Level Analysis")

                df = pd.DataFrame(result["words"])

                with st.expander("View Preprocessed Image"):
                    st.image(result["processed_image"])

            else:

                st.subheader("Object-Level Analysis")

                df = pd.DataFrame(result["objects"])

                if result["class_counts"]:

                    st.subheader("Object Distribution")

                    counts = pd.DataFrame(
                        list(result["class_counts"].items()),
                        columns=["Object", "Count"]
                    )

                    st.bar_chart(
                        counts.set_index("Object")
                    )

            if not df.empty:

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Results CSV",
                    data=df.to_csv(index=False),
                    file_name="recognition_results.csv",
                    mime="text/csv"
                )

            success, buffer = cv2.imencode(
                ".png",
                result["annotated_image"]
            )

            if success:

                st.download_button(
                    "Download Annotated Image",
                    data=buffer.tobytes(),
                    file_name="annotated_result.png",
                    mime="image/png"
                )

    except Exception as error:
        st.error(f"Recognition failed: {error}")

else:
    st.info("Upload an image to begin recognition.")

st.divider()

st.caption(
    "VisionLens AI | Artificial Intelligence Project"
)