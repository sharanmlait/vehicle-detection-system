"""
src/plate_reader.py  –  License-plate detection + OCR

Pipeline
--------
1.  Crop the vehicle bounding box from the frame.
2.  Try a secondary YOLO (plate_detector.pt) to find the plate sub-region.
    Falls back to the full vehicle crop if the model is not present.
3.  Pre-process the crop (denoise, contrast, threshold).
4.  Run EasyOCR to extract the text.
5.  Post-process: keep only alphanumerics, enforce length constraints.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

# ─────────────────────────────────────────────
#  Lazy-load heavy libraries (easyocr, ultralytics)
# ─────────────────────────────────────────────
_ocr_reader   = None
_plate_model  = None


def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        logger.info("Initialising EasyOCR (languages={})…", cfg.OCR_LANGUAGES)
        _ocr_reader = easyocr.Reader(cfg.OCR_LANGUAGES, gpu=cfg.DEVICE != "cpu")
        logger.success("EasyOCR ready")
    return _ocr_reader


def _get_plate_model():
    global _plate_model
    if _plate_model is None:
        model_path = Path(cfg.PLATE_MODEL)
        if model_path.exists():
            from ultralytics import YOLO
            logger.info("Loading plate-detection model: {}", model_path)
            _plate_model = YOLO(str(model_path))
        else:
            logger.warning(
                "Plate model not found at '{}'. Will use full vehicle crop for OCR.",
                model_path,
            )
            _plate_model = "fallback"
    return _plate_model


# ─────────────────────────────────────────────
#  Pre-processing
# ─────────────────────────────────────────────
def _preprocess_plate(img: np.ndarray) -> np.ndarray:
    """Enhance plate image for better OCR accuracy."""
    # Upscale small crops
    h, w = img.shape[:2]
    if w < 100:
        scale = 100 / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # CLAHE – adaptive histogram equalisation
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    eq    = clahe.apply(gray)
    # Bilateral filter – smooths while preserving edges
    bf    = cv2.bilateralFilter(eq, 9, 75, 75)
    # Adaptive threshold
    th    = cv2.adaptiveThreshold(
        bf, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
    )
    return th


def _clean_plate_text(raw: str) -> str:
    """Strip non-alphanumeric chars and normalise common OCR mistakes."""
    text = raw.upper().strip()
    # Remove everything except A-Z, 0-9
    text = re.sub(r"[^A-Z0-9]", "", text)
    # Common OCR confusion
    text = text.replace("O", "0").replace("I", "1").replace("L", "1")
    # Indian plate format: 2 letters + 2 digits + 1-2 letters + 4 digits  (loose validation)
    # Accept anything between 4-12 chars
    if 4 <= len(text) <= 12:
        return text
    return ""


# ─────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────
class PlateReader:
    def __init__(self):
        # Pre-load OCR engine at startup to avoid first-frame delay
        _get_ocr()
        _get_plate_model()

    def read(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        track_id: int,
        frame_number: int,
    ) -> Tuple[Optional[str], Optional[float], Optional[str]]:
        """
        Detect & read the license plate inside the vehicle bounding box.

        Parameters
        ----------
        frame        : full video frame (BGR)
        bbox         : (x1, y1, x2, y2) of the vehicle
        track_id     : for naming saved plate images
        frame_number : for naming saved plate images

        Returns
        -------
        (plate_text, confidence, saved_image_path)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        # Guard – clip to frame boundaries
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)

        vehicle_crop = frame[y1:y2, x1:x2]
        if vehicle_crop.size == 0:
            return None, None, None

        plate_crop = self._locate_plate(vehicle_crop)

        # Pre-process
        processed = _preprocess_plate(plate_crop)

        # OCR
        try:
            ocr    = _get_ocr()
            t0     = time.perf_counter()
            results = ocr.readtext(processed, detail=1, paragraph=False)
            elapsed = time.perf_counter() - t0
            logger.debug("OCR took {:.3f}s for track #{}", elapsed, track_id)
        except Exception as exc:
            logger.warning("OCR error: {}", exc)
            return None, None, None

        if not results:
            return None, None, None

        # Pick highest-confidence result
        best_text, best_conf = "", 0.0
        for (_bbox, text, conf) in results:
            if conf > best_conf:
                best_conf = conf
                best_text = text

        if best_conf < cfg.OCR_MIN_CONFIDENCE:
            return None, None, None

        clean = _clean_plate_text(best_text)
        if not clean:
            return None, None, None

        # Optionally save the plate crop
        save_path = None
        if cfg.PLATE_SAVE_IMAGES:
            fname     = cfg.PLATES_DIR / f"plate_t{track_id}_f{frame_number}.jpg"
            cv2.imwrite(str(fname), plate_crop)
            save_path = str(fname)

        logger.info(
            "Plate detected → '{}' (conf={:.2f}) track=#{}", clean, best_conf, track_id
        )
        return clean, round(best_conf, 3), save_path

    # ──────────────────────────────────────────
    #  Internal: locate plate sub-region
    # ──────────────────────────────────────────
    def _locate_plate(self, vehicle_crop: np.ndarray) -> np.ndarray:
        """
        Use the plate-detector YOLO if available; otherwise heuristically
        crop the lower-centre third of the vehicle image (where plates usually sit).
        """
        model = _get_plate_model()
        if model != "fallback":
            try:
                results = model.predict(
                    source  = vehicle_crop,
                    conf    = cfg.PLATE_CONFIDENCE,
                    imgsz   = cfg.PLATE_IMGSZ,
                    verbose = False,
                    device  = cfg.DEVICE,
                )[0]
                if len(results.boxes):
                    # Take the highest-confidence plate box
                    boxes   = results.boxes.xyxy.cpu().numpy()
                    confs   = results.boxes.conf.cpu().numpy()
                    best_i  = int(np.argmax(confs))
                    px1, py1, px2, py2 = [int(v) for v in boxes[best_i]]
                    crop    = vehicle_crop[py1:py2, px1:px2]
                    if crop.size > 0:
                        return crop
            except Exception as exc:
                logger.debug("Plate model inference failed: {}", exc)

        # Fallback heuristic: lower-centre strip
        h, w = vehicle_crop.shape[:2]
        y_start = int(h * 0.55)
        x_start = int(w * 0.15)
        x_end   = int(w * 0.85)
        strip   = vehicle_crop[y_start:h, x_start:x_end]
        return strip if strip.size > 0 else vehicle_crop
