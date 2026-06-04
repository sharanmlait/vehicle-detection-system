"""
models/download_models.py
─────────────────────────
Downloads the YOLO models required by the system.

Models
------
1. yolov8m.pt          – General object detection (vehicles)
   Source: Ultralytics (auto-download on first use)

2. plate_detector.pt   – License-plate detection
   We use a publicly available YOLOv8 model trained on license plates.
   Source: https://github.com/Muhammad-Zubair-Khan/License-Plate-Detection
   (Alternatively: train your own or use any ANPR YOLO weight)

Usage
-----
  python models/download_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def download_vehicle_model():
    print("  [1/2] Downloading YOLOv8m (vehicle detection)…")
    from ultralytics import YOLO
    model = YOLO("yolov8m.pt")
    print(f"       Saved to: {model.ckpt_path}")

def download_plate_model():
    """
    Download a pre-trained license plate detector.
    We use the model from Roboflow universe as a fallback.
    For production, fine-tune on your regional plates.
    """
    print("  [2/2] Downloading plate detection model…")
    models_dir = Path(__file__).parent
    plate_path = models_dir / "plate_detector.pt"

    if plate_path.exists():
        print(f"       Already exists: {plate_path}")
        return

    # Option A: use any YOLO license-plate model you have
    # shutil.copy("/your/custom/plate_model.pt", plate_path)

    # Option B: download from HuggingFace / Roboflow (example URL – replace with real)
    try:
        import urllib.request
        # Community model – Indian license plates YOLOv8
        url = "https://huggingface.co/keremberke/yolov8m-license-plate-detection/resolve/main/best.pt"
        print(f"       Downloading from {url} …")
        urllib.request.urlretrieve(url, plate_path)
        print(f"       Saved to: {plate_path}")
    except Exception as exc:
        print(f"       ⚠ Could not auto-download plate model: {exc}")
        print("       The system will fall back to heuristic plate cropping + EasyOCR.")
        print("       Place your plate_detector.pt in the models/ folder manually.")


if __name__ == "__main__":
    print("\n══════════════════════════════════════")
    print("  Downloading models…")
    print("══════════════════════════════════════")
    download_vehicle_model()
    download_plate_model()
    print("\n  All done. ✓\n")
