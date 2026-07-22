"""Final local verification using two different images through the complete Flask route."""

from pathlib import Path

import ultralytics

from app import app


def main() -> None:
    assets = Path(ultralytics.__file__).parent / "assets"
    samples = list(assets.glob("*.jpg"))[:2]
    assert len(samples) >= 2, "Two sample images are required for final verification."

    with app.test_client() as client:
        page = client.get("/")
        assert page.status_code == 200
        html = page.get_data(as_text=True)
        assert "Smart Object Detector" in html and "app.js" in html
        for sample in samples:
            with sample.open("rb") as image_file:
                response = client.post("/api/detect", data={"image": (image_file, sample.name)})
            payload = response.get_json()
            assert response.status_code == 200, payload
            assert payload["image"].startswith("data:image/jpeg;base64,")
            assert isinstance(payload["detections"], list)
            assert all(
                isinstance(item["name"], str) and isinstance(item["confidence"], (int, float)) and 0 <= item["confidence"] <= 100
                for item in payload["detections"]
            )
            print(f"{sample.name}: {len(payload['detections'])} detections — {payload['message']}")

    print("Final end-to-end verification passed with zero errors.")


if __name__ == "__main__":
    main()
