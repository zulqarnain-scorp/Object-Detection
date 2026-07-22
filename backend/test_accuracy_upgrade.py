"""Regression test for the YOLOv8 medium accuracy upgrade and confidence payload."""

import base64
import io
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics import YOLO

from app import DETECTION_CONFIDENCE, ROOT_DIR, app, decode_and_resize, model


def main() -> None:
    sample = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
    image_bytes = sample.read_bytes()
    image = decode_and_resize(image_bytes)

    # Baseline: the previous nano model evaluated on precisely the same image and threshold.
    nano = YOLO(str(ROOT_DIR / "yolov8n.pt"))
    nano_count = len(nano.predict(image, conf=DETECTION_CONFIDENCE, verbose=False)[0].boxes)

    with app.test_client() as client:
        response = client.post("/api/detect", data={"image": (io.BytesIO(image_bytes), sample.name)})
    payload = response.get_json()
    assert response.status_code == 200, payload
    assert len(payload["detections"]) > nano_count, (len(payload["detections"]), nano_count)
    assert all(0 <= item["confidence"] <= 100 for item in payload["detections"])
    assert all(isinstance(item["confidence"], (int, float)) for item in payload["detections"])

    # Confirm the returned annotated image is valid and medium-model boxes are within its bounds.
    encoded_image = payload["image"].split(",", 1)[1]
    annotated = cv2.imdecode(np.frombuffer(base64.b64decode(encoded_image), np.uint8), cv2.IMREAD_COLOR)
    assert annotated is not None and annotated.shape[:2] == image.shape[:2]
    boxes = model.predict(image, conf=DETECTION_CONFIDENCE, verbose=False)[0].boxes.xyxy.cpu().numpy()
    height, width = image.shape[:2]
    assert all(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height for x1, y1, x2, y2 in boxes)

    print(f"YOLOv8n: {nano_count} detections; YOLOv8m: {len(payload['detections'])} detections.")
    print("Confidence payload and bounding-box bounds verification passed.")


if __name__ == "__main__":
    main()
