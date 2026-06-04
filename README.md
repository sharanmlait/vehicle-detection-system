# 🚗 Vehicle Detection System for Petrol Pump

A production-ready computer vision pipeline that processes CCTV / dashcam footage from a petrol pump, detects vehicles, classifies them by type, reads their number plates, and logs everything into a database — all queryable through a live web dashboard.

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| **Detection** | YOLOv8 (Ultralytics) |
| **Tracking** | ByteTrack (via `supervision`) |
| **OCR** | EasyOCR |
| **Database** | SQLite (default) / PostgreSQL |
| **ORM** | SQLAlchemy 2.0 |
| **Dashboard** | Flask + Chart.js |
| **Video I/O** | OpenCV |
| **CLI** | Click |
| **Logging** | Loguru |

---

## 🗂️ Project Structure

```
vehicle_detection_system/
│
├── main.py                      ← CLI entry point
├── config.py                    ← All configuration (override via .env)
├── requirements.txt
├── setup.sh                     ← One-shot installer
├── .env.example                 ← Copy → .env and edit
│
├── src/
│   ├── __init__.py
│   ├── detector.py              ← YOLOv8 vehicle detection wrapper
│   ├── plate_reader.py          ← License plate detection + EasyOCR
│   ├── video_processor.py       ← Main processing pipeline (ByteTrack + LineZone)
│   └── database.py              ← SQLAlchemy models + DB helpers
│
├── dashboard/
│   ├── app.py                   ← Flask web app + REST API
│   └── templates/
│       ├── index.html           ← Sessions dashboard
│       └── session.html         ← Per-session detail + charts
│
├── models/
│   └── download_models.py       ← Auto-download YOLO weights
│
├── scripts/
│   └── migrate.py               ← Alembic DB migration helper
│
└── output/
    ├── logs/                    ← Daily rotating logs
    ├── detected_plates/         ← Cropped plate images (JPG)
    └── snapshots/               ← Annotated frame snapshots
```

---

## ⚡ Quick Start

### 1. Clone & Setup

```bash
git clone <repo-url>
cd vehicle_detection_system

# One command setup (creates .venv, installs deps, downloads YOLOv8, inits DB)
chmod +x setup.sh && ./setup.sh
```

### 2. Activate environment

```bash
source .venv/bin/activate    # Linux / macOS
# OR
.venv\Scripts\activate       # Windows
```

### 3. Process a video

```bash
python main.py process --video /path/to/petrol_pump_footage.mp4
```

Options:

```bash
python main.py process \
  --video    footage.mp4  \
  --device   cuda          \   # Use GPU (much faster)
  --skip-frames 3          \   # Process every 3rd frame
  --line-y   0.6           \   # Counting line at 60% of frame height
  --no-video                   # Skip annotated video output
```

### 4. Launch dashboard

```bash
python main.py dashboard
# Open http://localhost:5000
```

---

## 🗄️ Database Schema

### `processing_sessions`
| Column | Type | Description |
|---|---|---|
| id | INT PK | Auto-increment |
| video_path | TEXT | Full path to input video |
| video_filename | TEXT | Basename |
| start_time | DATETIME | Processing start |
| end_time | DATETIME | Processing end |
| total_frames | INT | Total frames in video |
| processed_frames | INT | Frames actually processed |
| video_fps | FLOAT | Video frame rate |
| video_duration_s | FLOAT | Duration in seconds |
| status | TEXT | pending / running / done / error |

### `detected_vehicles`
| Column | Type | Description |
|---|---|---|
| id | INT PK | |
| session_id | INT FK | → processing_sessions |
| track_id | INT | ByteTrack unique ID |
| vehicle_type | TEXT | `two_wheeler` / `four_wheeler` / `heavy_vehicle` |
| coco_class_name | TEXT | car, motorcycle, truck, bus… |
| number_plate | TEXT | OCR result (nullable) |
| plate_confidence | FLOAT | OCR confidence score |
| plate_image_path | TEXT | Path to saved plate crop |
| detection_confidence | FLOAT | YOLO detection score |
| frame_number | INT | Frame where vehicle was counted |
| entry_timestamp | DATETIME | Wall-clock time of count |
| bbox_x1/y1/x2/y2 | INT | Bounding box pixels |

### `vehicle_counts`
| Column | Type | Description |
|---|---|---|
| id | INT PK | |
| session_id | INT FK | |
| timestamp | DATETIME | Snapshot time |
| frame_number | INT | Video frame number |
| video_time_seconds | FLOAT | Position in video |
| two_wheeler_count | INT | Cumulative count |
| four_wheeler_count | INT | Cumulative count |
| heavy_vehicle_count | INT | Cumulative count |
| total_count | INT | Sum of all |

---

## 🔌 REST API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/sessions` | List all sessions |
| GET | `/api/sessions/<id>` | Session summary + counts |
| GET | `/api/sessions/<id>/timeline` | Count snapshots over time |
| GET | `/api/sessions/<id>/vehicles` | Paginated vehicle list (filter by type / plate) |
| GET | `/api/sessions/<id>/export` | Download CSV |
| GET | `/plates/<filename>` | Serve plate crop images |

---

## 🎛️ Configuration

Copy `.env.example` to `.env` and edit:

```env
DATABASE_URL=sqlite:///vehicle_data.db   # or PostgreSQL URL
YOLO_MODEL=yolov8m.pt                   # n/s/m/l/x (speed vs accuracy)
DEVICE=cpu                               # cpu | cuda | mps
SKIP_FRAMES=2                            # higher = faster but may miss vehicles
COUNT_LINE_Y_FRACTION=0.55               # tune to your camera angle
SAVE_ANNOTATED_VIDEO=true
```

---

## 🏎️ GPU Acceleration

For best performance on 2-hour videos, use a CUDA GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# Then set DEVICE=cuda in .env
```

Processing speed (approx):
| Hardware | ~FPS |
|---|---|
| CPU (i7) | 3–8 fps |
| GPU (RTX 3060) | 40–80 fps |

With `SKIP_FRAMES=3` a 2-hour video at 30fps ≈ **72,000 frames → ~24,000 processed**.

---

## 📸 License Plate Detection

The system uses a two-stage approach:
1. **Primary**: A dedicated plate-detector YOLO model (download: `python models/download_models.py`)
2. **Fallback**: Heuristic crop of the lower-centre of the vehicle + EasyOCR

For Indian number plates, EasyOCR works well with `en` + `hi` languages.

To improve accuracy:
- Fine-tune YOLOv8 on local plate images (Roboflow is great for annotation)
- Add `"hi"` to `OCR_LANGUAGES` in config for Hindi characters

---

## 🛠️ CLI Commands

```bash
python main.py process --video VIDEO      # Process video
python main.py dashboard                  # Launch web UI
python main.py list-sessions              # Print session list
python main.py report --session 1         # Print + optional CSV export
python main.py db-init                    # Initialise DB schema
```

---

## 📊 Dashboard Features

- **Global vehicle counts** across all sessions
- **Per-session vehicle log** with plate numbers
- **Timeline chart** (cumulative counts over video time)
- **Doughnut chart** (type distribution)
- **Hourly bar chart** (traffic pattern)
- **Filter** by vehicle type or plate number
- **CSV export** per session
- **Plate image viewer** (click to enlarge)

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/
```

---

## 📝 License

MIT License. Free for commercial and personal use.
