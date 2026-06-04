"""
src/detector.py  –  YOLOv8 wrapper for vehicle detection
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from loguru import logger
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class VehicleDetector:
    """
    Wraps YOLOv8 and filters detections to vehicle classes only.

    Returns supervision-compatible Detections objects so they can be
    piped directly into ByteTrack + LineZone.
    """

    def __init__(self):
        logger.info("Loading YOLO model: {}", cfg.YOLO_MODEL)
        self.model = YOLO(cfg.YOLO_MODEL)
        self.model.fuse()                       # fuses Conv+BN → faster inference
        self.class_ids_of_interest = set(cfg.VEHICLE_CLASSES.keys())
        logger.success("YOLO model loaded on device={}", cfg.DEVICE)

    # ──────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────
    def detect(self, frame: np.ndarray):
        """
        Run inference on a single BGR frame.

        Returns
        -------
        supervision.Detections  (xyxy, confidence, class_id arrays + tracker_id=None)
        """
        import supervision as sv  # lazy import keeps startup fast

        results = self.model.predict(
            source     = frame,
            conf       = cfg.YOLO_CONFIDENCE,
            iou        = cfg.YOLO_IOU,
            imgsz      = cfg.YOLO_IMGSZ,
            device     = cfg.DEVICE,
            verbose    = False,
            classes    = list(self.class_ids_of_interest),
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        return detections

    # ──────────────────────────────────────────
    #  Category helpers
    # ──────────────────────────────────────────
    @staticmethod
    def classify(class_id: int) -> str:
        """Map COCO class-id → our three categories."""
        if class_id in cfg.TWO_WHEELER_IDS:
            return "two_wheeler"
        if class_id in cfg.FOUR_WHEELER_IDS:
            return "four_wheeler"
        if class_id in cfg.HEAVY_VEHICLE_IDS:
            return "heavy_vehicle"
        return "other"

    @staticmethod
    def class_name(class_id: int) -> str:
        return cfg.VEHICLE_CLASSES.get(class_id, "unknown")
