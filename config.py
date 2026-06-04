"""
config.py  –  Central configuration for Vehicle Detection System
All tuneable parameters live here.  Override via .env or CLI flags.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
OUTPUT_DIR      = BASE_DIR / "output"
LOG_DIR         = OUTPUT_DIR / "logs"
PLATES_DIR      = OUTPUT_DIR / "detected_plates"
SNAPSHOTS_DIR   = OUTPUT_DIR / "snapshots"
MODELS_DIR      = BASE_DIR / "models"

for _d in [OUTPUT_DIR, LOG_DIR, PLATES_DIR, SNAPSHOTS_DIR, MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
#  Database
# ──────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{BASE_DIR / 'vehicle_data.db'}"
)

# ──────────────────────────────────────────────
#  YOLO – Vehicle Detection
# ──────────────────────────────────────────────
YOLO_MODEL          = os.getenv("YOLO_MODEL", "yolov8m.pt")   # n/s/m/l/x
YOLO_CONFIDENCE     = float(os.getenv("YOLO_CONFIDENCE", "0.45"))
YOLO_IOU            = float(os.getenv("YOLO_IOU", "0.45"))
YOLO_IMGSZ          = int(os.getenv("YOLO_IMGSZ", "640"))
DEVICE              = os.getenv("DEVICE", "cpu")               # "cuda" / "mps" / "cpu"

# COCO class IDs we care about
VEHICLE_CLASSES = {
    1:  "bicycle",
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    6:  "train",
    7:  "truck",
    8:  "boat",
}

# Category mapping → DB category
TWO_WHEELER_IDS    = {1, 3}            # bicycle, motorcycle
FOUR_WHEELER_IDS   = {2}               # car
HEAVY_VEHICLE_IDS  = {5, 6, 7}        # bus, train, truck

# ──────────────────────────────────────────────
#  License-Plate Model (secondary YOLO)
# ──────────────────────────────────────────────
PLATE_MODEL        = os.getenv("PLATE_MODEL", str(MODELS_DIR / "plate_detector.pt"))
PLATE_CONFIDENCE   = float(os.getenv("PLATE_CONFIDENCE", "0.40"))
PLATE_IMGSZ        = int(os.getenv("PLATE_IMGSZ", "320"))
OCR_LANGUAGES      = ["en"]           # add "hi" for Hindi, "mr" for Marathi, etc.
OCR_MIN_CONFIDENCE = 0.35             # discard low-confidence OCR results
PLATE_SAVE_IMAGES  = True             # save cropped plate images to disk

# ──────────────────────────────────────────────
#  Tracker  (ByteTrack via supervision)
# ──────────────────────────────────────────────
TRACKER_FRAME_RATE        = int(os.getenv("TRACKER_FRAME_RATE", "25"))
TRACKER_TRACK_ACTIVATION_THRESHOLD = 0.25
TRACKER_LOST_TRACK_BUFFER = 30         # frames before track is removed
TRACKER_MINIMUM_MATCHING_THRESHOLD   = 0.8
TRACKER_MINIMUM_CONSECUTIVE_FRAMES   = 2

# ──────────────────────────────────────────────
#  Counting Line
#  Expressed as fraction of frame (0.0 – 1.0).
#  The line spans the full width at this Y fraction.
# ──────────────────────────────────────────────
COUNT_LINE_Y_FRACTION   = float(os.getenv("COUNT_LINE_Y_FRACTION", "0.55"))
COUNT_LINE_COLOR        = (0, 255, 255)   # BGR – cyan
COUNT_LINE_THICKNESS    = 3

# ──────────────────────────────────────────────
#  Video Processing
# ──────────────────────────────────────────────
SKIP_FRAMES         = int(os.getenv("SKIP_FRAMES", "2"))       # process every Nth frame
MAX_VIDEO_HOURS     = 2
SAVE_ANNOTATED_VIDEO = os.getenv("SAVE_ANNOTATED_VIDEO", "true").lower() == "true"
ANNOTATED_FPS        = 15              # output annotated video FPS
SNAPSHOT_INTERVAL    = 300            # save dashboard snapshot every N frames

# ──────────────────────────────────────────────
#  Flask Dashboard
# ──────────────────────────────────────────────
FLASK_HOST  = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT  = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

# ──────────────────────────────────────────────
#  Annotation colours  (BGR)
# ──────────────────────────────────────────────
BBOX_COLORS = {
    "two_wheeler":    (0, 165, 255),   # orange
    "four_wheeler":   (0, 255, 0),     # green
    "heavy_vehicle":  (0, 0, 255),     # red
}
LABEL_FONT_SCALE = 0.55
LABEL_THICKNESS  = 2
