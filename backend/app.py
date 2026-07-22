"""Local Flask API and static frontend host for Smart Object Detector."""

import base64
import io
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
# Keep Ultralytics settings inside the project, avoiding any user-profile dependency.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

FRONTEND_DIR = ROOT_DIR / "frontend"
UPLOADS_DIR = ROOT_DIR / "uploads"
# Accuracy-oriented local model. Ultralytics downloads this file automatically on first run.
MODEL_PATH = ROOT_DIR / "yolov8m.pt"
# Tune this single value to trade off recall (lower) against false positives (higher).
DETECTION_CONFIDENCE = 0.25
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1920

UPLOADS_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
model = YOLO(str(MODEL_PATH))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def decode_and_resize(file_bytes: bytes) -> np.ndarray:
    """Validate and decode an image, constraining its longest edge for fast local inference."""
    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc

    if max(image.size) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)

    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def image_data_url(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Could not encode the annotated image.")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="Image is too large. Please upload a JPG or PNG under 10 MB."), 413


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.post("/api/detect")
def detect():
    if "image" not in request.files:
        return jsonify(error="Select an image file before running detection."), 400

    upload = request.files["image"]
    if not upload.filename:
        return jsonify(error="Select an image file before running detection."), 400
    if not allowed_file(upload.filename):
        return jsonify(error="Unsupported file type. Please upload a JPG or PNG image."), 400

    try:
        original = decode_and_resize(upload.read())
        result = model.predict(original, conf=DETECTION_CONFIDENCE, verbose=False)[0]
        annotated = result.plot()
        detections = [
            {
                "name": result.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]) * 100, 1),
            }
            for box in result.boxes
        ]
        message = (
            f"Found {len(detections)} object{'s' if len(detections) != 1 else ''}."
            if detections
            else "No objects were detected. Try a clearer or closer image."
        )
        return jsonify(image=image_data_url(annotated), detections=detections, message=message)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Detection failed")
        return jsonify(error="Detection could not be completed. Please try another image."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
