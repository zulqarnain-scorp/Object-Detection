"""Smoke test for the local YOLOv8 model download and loading."""

from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolov8m.pt")
    print(f"YOLOv8 model loaded successfully: {model.ckpt_path}")


if __name__ == "__main__":
    main()
