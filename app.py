
import os
import uuid
import gc

# Limit CPU thread usage before importing PyTorch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps

import torch

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from ultralytics import YOLO

app = Flask(__name__)

app.config["SECRET_KEY"] = "change-this-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load the model only when detection is requested
model = None


def get_model():
    global model

    if model is None:
        model = YOLO(MODEL_PATH)

    return model


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def prepare_image(input_path, output_path):
    """Resize large images before YOLO inference."""

    with Image.open(input_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        # Limit image dimensions to reduce memory usage
        image.thumbnail((1280, 1280))

        image.save(
            output_path,
            format="JPEG",
            quality=85,
            optimize=True
        )


def run_detection(input_path, output_path):
    """Run YOLO detection and release temporary memory."""

    predictions = None
    result = None
    detections = []

    try:
        yolo_model = get_model()

        predictions = yolo_model.predict(
            source=input_path,
            conf=0.50,
            imgsz=320,
            device="cpu",
            max_det=20,
            verbose=False
        )

        result = predictions[0]

        # Save image with bounding boxes
        result.save(filename=output_path)

        # Extract detection information
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            detections.append({
                "class_name": yolo_model.names[class_id],
                "confidence": round(confidence * 100, 2)
            })

        return detections

    finally:
        # Release temporary prediction objects
        result = None
        predictions = None
        gc.collect()


@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        if "image" not in request.files:
            return render_template(
                "index.html",
                error="Please select an image."
            )

        file = request.files["image"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="No image selected."
            )

        if not allowed_file(file.filename):
            return render_template(
                "index.html",
                error="Please upload a JPG, JPEG, PNG or WEBP image."
            )

        unique_id = uuid.uuid4().hex

        try:
            original_name = secure_filename(file.filename)
            extension = original_name.rsplit(".", 1)[1].lower()

            unique_name = f"{unique_id}.{extension}"

            upload_path = os.path.join(
                UPLOAD_FOLDER,
                unique_name
            )

            inference_path = os.path.join(
                UPLOAD_FOLDER,
                f"inference_{unique_id}.jpg"
            )

            result_name = f"result_{unique_id}.jpg"

            result_path = os.path.join(
                RESULT_FOLDER,
                result_name
            )

            # Save original uploaded image
            file.save(upload_path)

            # Prepare smaller image for inference
            prepare_image(upload_path, inference_path)

            # Run object detection
            detections = run_detection(
                inference_path,
                result_path
            )

            return render_template(
                "result.html",
                original_image=url_for(
                    "static",
                    filename=f"uploads/{unique_name}"
                ),
                result_image=url_for(
                    "static",
                    filename=f"results/{result_name}"
                ),
                detections=detections,
                total=len(detections)
            )

        except Exception as e:
            app.logger.exception("Detection failed")

            return render_template(
                "index.html",
                error=f"Detection failed: {str(e)}"
            )

        finally:
            # Remove temporary inference image
            if "inference_path" in locals():
                if os.path.exists(inference_path):
                    os.remove(inference_path)

            gc.collect()

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=False)
