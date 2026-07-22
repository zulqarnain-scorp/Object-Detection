# Smart Object Detector

Smart Object Detector is a local, full-stack computer-vision web app. Upload a JPG or PNG photo to detect common objects, view YOLOv8 bounding boxes, inspect confidence scores, and download the labeled result.

## Tech stack

- YOLOv8 medium (`yolov8m.pt`) through the Ultralytics Python library
- Flask API and static-file host
- OpenCV for image handling and annotation output
- HTML, CSS, and vanilla JavaScript frontend

## Local setup

1. Install Python 3.12 or later.
2. From the project folder, create and activate an environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Run the app:

   ```powershell
   $env:YOLO_CONFIG_DIR = (Join-Path $PWD '.ultralytics')
   python backend\app.py
   ```

5. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

The first run downloads the free pretrained `yolov8m.pt` file into the project. After that, inference runs fully locally. No API key, paid API, or cloud inference is used. Change `DETECTION_CONFIDENCE` in `backend/app.py` to tune how readily objects are included (the default is 0.25).

## Verification

Run the independent backend checks with:

```powershell
$env:YOLO_CONFIG_DIR = (Join-Path $PWD '.ultralytics')
python backend\test_api.py
python backend\test_e2e.py
python backend\test_accuracy_upgrade.py
```

These tests cover successful detection, invalid file types, no-object responses, image resizing, two end-to-end image detections, and a medium-versus-nano multi-object comparison with confidence and bounding-box checks.
