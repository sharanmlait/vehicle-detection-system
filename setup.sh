#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  setup.sh  –  One-shot environment setup for Vehicle Detection System
# ─────────────────────────────────────────────────────────────

set -e
echo ""
echo "══════════════════════════════════════════"
echo "   Vehicle Detection System – Setup"
echo "══════════════════════════════════════════"

# ── Python check ──────────────────────────────
python_cmd=""
for cmd in python3.11 python3.10 python3.9 python3 python; do
  if command -v "$cmd" &>/dev/null; then
    ver=$($cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    major=${ver%.*}; minor=${ver#*.}
    if [ "$major" -eq 3 ] && [ "$minor" -ge 9 ]; then
      python_cmd=$cmd; echo "  ✔ Found $cmd ($ver)"; break
    fi
  fi
done

if [ -z "$python_cmd" ]; then
  echo "  ✖ Python 3.9+ not found. Install it and re-run."; exit 1
fi

# ── Virtual environment ───────────────────────
if [ ! -d ".venv" ]; then
  echo "  Creating virtual environment (.venv)…"
  $python_cmd -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip wheel --quiet

# ── Core dependencies ─────────────────────────
echo "  Installing dependencies (this may take a few minutes)…"
pip install -r requirements.txt --quiet

# ── PyTorch (CPU by default) ──────────────────
echo "  Checking PyTorch…"
python -c "import torch; print(f'  ✔ PyTorch {torch.__version__} (cuda={torch.cuda.is_available()})')" 2>/dev/null \
  || pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet

# ── Download YOLOv8 model ─────────────────────
echo "  Downloading YOLOv8m model…"
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt'); print('  ✔ yolov8m.pt ready')"

# ── Initialise DB ─────────────────────────────
echo "  Initialising database…"
python main.py db-init

# ── Output dirs ───────────────────────────────
mkdir -p output/logs output/detected_plates output/snapshots models

echo ""
echo "══════════════════════════════════════════"
echo "  Setup complete! 🎉"
echo ""
echo "  Process a video:"
echo "    source .venv/bin/activate"
echo "    python main.py process --video /path/to/video.mp4"
echo ""
echo "  Launch dashboard:"
echo "    python main.py dashboard"
echo "  Then open  http://localhost:5000"
echo "══════════════════════════════════════════"
