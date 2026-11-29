
import os
import uuid
import streamlit as st
from ultralytics import YOLO
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="YOLO Face Detection",
    page_icon="🔍",
    layout="centered"
)

# Application title
st.title("YOLO Face Detection System")
st.write("Upload an image to detect Catherine using the trained YOLO model.")

# Model location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Face"):
        with st.spinner("Detecting face..."):
            model = load_model()

            results = model.predict(
                source=image,
                conf=0.50,
                imgsz=416,
                device="cpu",
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                plotted_image = result.plot()
                result_image = Image.fromarray(
                    plotted_image[:, :, ::-1]
                )

                st.success("Face detection completed!")
                st.image(
                    result_image,
                    caption="Detection Result",
                    use_container_width=True
                )

                st.subheader("Detection Details")

                for box in boxes:
                    confidence = float(box.conf[0])
                    st.write(
                        f"Catherine detected — Confidence: {confidence:.2%}"
                    )
            else:
                st.warning("No face detected in this image.")
