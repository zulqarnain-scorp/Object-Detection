"""Independent API checks for detection and all required error conditions."""

import io
from pathlib import Path

import cv2
import numpy as np

from app import app


def encode_jpg(image: np.ndarray) -> io.BytesIO:
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return io.BytesIO(encoded.tobytes())


def main() -> None:
    assets = Path(__import__("ultralytics").__file__).parent / "assets"
    sample = next(assets.glob("*.jpg"), None)
    if sample is None:
        raise FileNotFoundError("Ultralytics sample JPG was not found for the API test.")

    with app.test_client() as client:
        with sample.open("rb") as image_file:
            response = client.post("/api/detect", data={"image": (image_file, "sample.jpg")})
        payload = response.get_json()
        assert response.status_code == 200 and payload["detections"] and payload["image"].startswith("data:image/jpeg;base64,")
        print(f"Detection test passed: {payload['message']}")

        response = client.post("/api/detect", data={"image": (io.BytesIO(b"not an image"), "notes.txt")})
        assert response.status_code == 400 and "Unsupported file type" in response.get_json()["error"]
        print("Invalid file type test passed.")

        blank = np.full((240, 320, 3), 255, dtype=np.uint8)
        response = client.post("/api/detect", data={"image": (encode_jpg(blank), "blank.jpg")})
        assert response.status_code == 200 and not response.get_json()["detections"]
        print("No-object test passed.")

        large = np.full((2100, 3000, 3), 255, dtype=np.uint8)
        response = client.post("/api/detect", data={"image": (encode_jpg(large), "large.jpg")})
        assert response.status_code == 200
        print("Oversized-dimension resize test passed.")


if __name__ == "__main__":
    main()
