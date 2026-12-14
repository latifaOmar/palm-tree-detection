
import streamlit as st
import tempfile
import hashlib
import os
import csv
import io

import numpy as np

from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Palm Tree AI Detection",
    page_icon="🌴",
    layout="wide"
)


# =====================================================
# WEB - APPLICATION HEADER
# =====================================================

st.title("🌴 Palm Tree AI Detection System")

st.markdown(
    """
    ### AI-Based Date Palm Detection and Counting

    Upload your trained YOLO11 Nano model and satellite imagery.
    The system will automatically detect and count individual
    date palm trees using artificial intelligence.
    """
)

st.divider()


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_yolo_model(model_path):

    model = YOLO(model_path)

    return model


def save_uploaded_model(model_bytes):

    model_hash = hashlib.sha256(
        model_bytes
    ).hexdigest()

    model_directory = (
        Path(tempfile.gettempdir())
        / "palm_tree_ai_models"
    )

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        model_directory
        / f"{model_hash}.pt"
    )

    if not model_path.exists():

        with open(model_path, "wb") as file:

            file.write(model_bytes)

    return str(model_path)


# =====================================================
# CSV REPORT GENERATION
# =====================================================

def create_detection_csv(detections):

    output = io.StringIO()

    writer = csv.DictWriter(
        output,
        fieldnames=[
            "Palm_Tree_ID",
            "Confidence_Score",
            "Class"
        ]
    )

    writer.writeheader()

    for detection in detections:

        writer.writerow(detection)

    return output.getvalue().encode("utf-8")


# =====================================================
# SIDEBAR SETTINGS
# =====================================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.60,
    step=0.05,
    help="Minimum confidence required for a detection."
)

image_size = st.sidebar.selectbox(
    "Inference Image Size",
    options=[320, 480, 640, 960, 1280],
    index=2
)

st.sidebar.info(
    """
    The confidence threshold determines which
    detections are accepted.

    A higher threshold generally rejects more
    low-confidence detections.
    """
)


# =====================================================
# MODEL AND IMAGE UPLOAD
# =====================================================

st.subheader("Step 1: Upload Your Trained AI Model")

model_file = st.file_uploader(
    "Upload YOLO11 trained model (.pt)",
    type=["pt"],
    help="Upload your best.pt trained model."
)

st.subheader("Step 2: Upload Satellite Imagery")

image_file = st.file_uploader(
    "Upload satellite image",
    type=["jpg", "jpeg", "png"],
    help="Upload a satellite or aerial image."
)


# =====================================================
# MODEL STATUS
# =====================================================

model = None

if model_file is not None:

    try:

        with st.spinner("Loading trained AI model..."):

            model_path = save_uploaded_model(
                model_file.getvalue()
            )

            model = load_yolo_model(model_path)

        st.success("Trained YOLO model loaded successfully.")

    except Exception as error:

        st.error(
            f"Unable to load the uploaded model: {error}"
        )


# =====================================================
# IMAGE PREVIEW
# =====================================================

original_image = None

if image_file is not None:

    try:

        original_image = Image.open(
            image_file
        ).convert("RGB")

        st.subheader("Uploaded Satellite Image")

        st.image(
            original_image,
            caption="Original satellite imagery",
            use_container_width=True
        )

        st.caption(
            f"Image dimensions: "
            f"{original_image.width} × "
            f"{original_image.height} pixels"
        )

    except Exception as error:

        st.error(
            f"Unable to read the uploaded image: {error}"
        )


# =====================================================
# RUN AI DETECTION
# =====================================================

st.divider()

st.subheader("Step 3: Detect and Count Palm Trees")

if st.button(
    "🌴 Run Palm Tree Detection",
    type="primary",
    use_container_width=True
):

    if model is None:

        st.error(
            "Please upload a valid trained YOLO model first."
        )

    elif original_image is None:

        st.error(
            "Please upload a satellite image first."
        )

    else:

        try:

            with st.spinner(
                "AI model is detecting palm trees..."
            ):

                results = model.predict(
                    source=np.array(original_image),
                    conf=confidence,
                    imgsz=image_size,
                    device="cpu",
                    verbose=False
                )

                result = results[0]

                # Get number of detected objects

                if result.boxes is not None:

                    boxes = result.boxes

                    total_palms = len(boxes)

                else:

                    boxes = None

                    total_palms = 0

                # Generate annotated image

                annotated_array = result.plot()

                # YOLO plot output is BGR.
                # Convert it to RGB for Pillow.

                annotated_array = annotated_array[:, :, ::-1]

                annotated_image = Image.fromarray(
                    annotated_array
                )

                # Collect detection information

                detections = []

                if boxes is not None:

                    for index, box in enumerate(boxes):

                        confidence_score = float(
                            box.conf[0]
                        )

                        class_id = int(
                            box.cls[0]
                        )

                        class_name = (
                            model.names[class_id]
                        )

                        detections.append({
                            "Palm_Tree_ID": index + 1,
                            "Confidence_Score": round(
                                confidence_score, 4
                            ),
                            "Class": class_name
                        })

                # Store results in session state

                st.session_state["annotated_image"] = (
                    annotated_image
                )

                st.session_state["total_palms"] = (
                    total_palms
                )

                st.session_state["detections"] = (
                    detections
                )

                st.session_state["original_filename"] = (
                    image_file.name
                )

                st.session_state["threshold"] = confidence

                st.success(
                    "Palm tree detection completed successfully!"
                )

        except Exception as error:

            st.error(
                f"Detection failed: {error}"
            )


# =====================================================
# DISPLAY RESULTS
# =====================================================

if "annotated_image" in st.session_state:

    st.divider()

    st.header("Detection Results")

    total_palms = st.session_state["total_palms"]

    detections = st.session_state["detections"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Palm Trees Detected",
        total_palms
    )

    col2.metric(
        "Confidence Threshold",
        f"{st.session_state['threshold']:.2f}"
    )

    col3.metric(
        "Detection Records",
        len(detections)
    )

    st.subheader("Annotated Satellite Image")

    st.image(
        st.session_state["annotated_image"],
        caption="AI-detected palm trees with bounding boxes",
        use_container_width=True
    )

    # Detection details

    st.subheader("Individual Detection Information")

    if detections:

        st.dataframe(
            detections,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No palm trees were detected in this image."
        )

    # Prepare downloadable annotated image

    image_buffer = io.BytesIO()

    st.session_state["annotated_image"].save(
        image_buffer,
        format="PNG"
    )

    image_bytes = image_buffer.getvalue()

    # Prepare downloadable CSV

    csv_bytes = create_detection_csv(
        detections
    )

    st.subheader("Download Results")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download Annotated Image",
            data=image_bytes,
            file_name="palm_tree_detection.png",
            mime="image/png",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="Download Counting Report (CSV)",
            data=csv_bytes,
            file_name="palm_tree_counting_report.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# APPLICATION FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    **Palm Tree AI Detection System**

    By Latifa Omar

    

    UAE AI-based date palm detection
    and agricultural counting.
    """
)
