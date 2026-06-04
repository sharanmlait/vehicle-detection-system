"""
src/video_processor.py  -  Core processing pipeline
Counts every unique vehicle track detected (no line crossing needed).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Set

import cv2
import numpy as np
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from src.detector import VehicleDetector
from src.plate_reader import PlateReader
from src import database as db


class VideoProcessor:

    def __init__(self):
        db.init_db()
        self.detector     = VehicleDetector()
        self.plate_reader = PlateReader()

    def process(self, video_path: str) -> int:
        import supervision as sv

        video_path = str(Path(video_path).resolve())
        logger.info("Opening video: {}", video_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s   = total_frames / fps

        logger.info("Video info: {}x{} @ {:.1f}fps | {} frames | {:.1f}s ({:.1f}min)",
                    width, height, fps, total_frames, duration_s, duration_s / 60)

        session_id = db.create_session_record(video_path, total_frames, fps, duration_s)

        # Tracker
        tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=50,
            minimum_matching_threshold=0.8,
            minimum_consecutive_frames=3,
            frame_rate=int(fps),
        )

        # Output video
        out_writer = None
        if cfg.SAVE_ANNOTATED_VIDEO:
            out_path  = str(cfg.OUTPUT_DIR / f"annotated_{Path(video_path).stem}.mp4")
            fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(out_path, fourcc, cfg.ANNOTATED_FPS, (width, height))
            logger.info("Writing annotated video -> {}", out_path)

        # State
        counts: Dict[str, int]  = {"two_wheeler": 0, "four_wheeler": 0, "heavy_vehicle": 0}
        seen_track_ids: Set[int] = set()   # all tracks ever seen
        stable_tracks: Dict[int, int] = {} # track_id -> consecutive frame count
        counted_ids: Set[int]    = set()   # tracks committed to DB
        plate_cache: Dict[int, str] = {}

        frame_idx = 0
        processed = 0
        t_start   = time.perf_counter()

        # Counting line Y position
        line_y = int(height * cfg.COUNT_LINE_Y_FRACTION)

        logger.info("Starting frame loop... (SKIP_FRAMES={})", cfg.SKIP_FRAMES)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_idx % cfg.SKIP_FRAMES != 0:
                    if out_writer:
                        out_writer.write(frame)
                    continue

                processed += 1

                # Detect
                detections = self.detector.detect(frame)

                # Track
                detections = tracker.update_with_detections(detections)

                if detections.tracker_id is not None and len(detections) > 0:
                    for i in range(len(detections)):
                        tid       = int(detections.tracker_id[i])
                        class_id  = int(detections.class_id[i])
                        conf      = float(detections.confidence[i])
                        bbox      = detections.xyxy[i].astype(int).tolist()

                        # Count every stable unique track (seen 5+ times)
                        stable_tracks[tid] = stable_tracks.get(tid, 0) + 1

                        if tid not in counted_ids and stable_tracks[tid] >= 5:
                            counted_ids.add(tid)
                            category   = VehicleDetector.classify(class_id)
                            class_name = VehicleDetector.class_name(class_id)
                            counts[category] = counts.get(category, 0) + 1

                            # License plate
                            plate_text, plate_conf, plate_img = None, None, None
                            if tid not in plate_cache:
                                try:
                                    plate_text, plate_conf, plate_img = self.plate_reader.read(
                                        frame, bbox, tid, frame_idx
                                    )
                                except Exception as e:
                                    logger.debug("Plate read error: {}", e)
                                plate_cache[tid] = plate_text or ""
                            else:
                                plate_text = plate_cache[tid] or None

                            # Save to DB
                            db.insert_vehicle(
                                session_id=session_id,
                                track_id=tid,
                                vehicle_type=category,
                                coco_class_name=class_name,
                                detection_confidence=conf,
                                frame_number=frame_idx,
                                bbox=bbox,
                                number_plate=plate_text,
                                plate_confidence=plate_conf,
                                plate_image_path=plate_img,
                            )

                            logger.info(
                                "[Frame {:>6}] COUNTED {} #{} | plate={} | Total={}",
                                frame_idx, category, tid, plate_text,
                                sum(counts.values())
                            )

                # Periodic snapshot
                if processed % cfg.SNAPSHOT_INTERVAL == 0:
                    db.upsert_count_snapshot(
                        session_id=session_id,
                        frame_number=frame_idx,
                        video_time_s=frame_idx / fps,
                        counts=counts,
                    )
                    elapsed = time.perf_counter() - t_start
                    pct = 100 * frame_idx / max(total_frames, 1)
                    logger.info(
                        "Progress {:.1f}% | frame={}/{} | elapsed={:.0f}s | counts={}",
                        pct, frame_idx, total_frames, elapsed, counts,
                    )

                # Annotate frame
                annotated = self._annotate(frame, detections, counts, line_y, plate_cache)
                if out_writer:
                    out_writer.write(annotated)

        except KeyboardInterrupt:
            logger.warning("Processing interrupted by user.")
        finally:
            cap.release()
            if out_writer:
                out_writer.release()

        # Final snapshot
        db.upsert_count_snapshot(
            session_id=session_id,
            frame_number=frame_idx,
            video_time_s=frame_idx / fps,
            counts=counts,
        )
        db.finalise_session(session_id, processed)

        elapsed = time.perf_counter() - t_start
        logger.success(
            "Done. Session #{} | processed={} frames in {:.1f}s | counts={}",
            session_id, processed, elapsed, counts,
        )
        return session_id

    def _annotate(self, frame, detections, counts, line_y, plate_cache):
        annotated = frame.copy()

        # Draw counting line
        h, w = frame.shape[:2]
        cv2.line(annotated, (0, line_y), (w, line_y), cfg.COUNT_LINE_COLOR, cfg.COUNT_LINE_THICKNESS)
        cv2.putText(annotated, "Detection Zone", (10, line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cfg.COUNT_LINE_COLOR, 1)

        # Draw bounding boxes manually (no deprecated annotators)
        if detections.tracker_id is not None and len(detections) > 0:
            for i in range(len(detections)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                class_id = int(detections.class_id[i])
                tid      = int(detections.tracker_id[i])
                cat      = VehicleDetector.classify(class_id)
                color    = cfg.BBOX_COLORS.get(cat, (200, 200, 200))
                plate    = plate_cache.get(tid, "")

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{cat.replace('_',' ')} #{tid}"
                if plate:
                    label += f" | {plate}"
                cv2.putText(annotated, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # HUD overlay
        annotated = self._draw_hud(annotated, counts)
        return annotated

    @staticmethod
    def _draw_hud(frame, counts):
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (320, 125), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        lines = [
            ("Vehicle Detection System",              (255, 255, 255)),
            (f"  Two-wheelers  : {counts.get('two_wheeler',  0):>4}", (0, 165, 255)),
            (f"  Four-wheelers : {counts.get('four_wheeler', 0):>4}", (0, 255,   0)),
            (f"  Heavy vehicles: {counts.get('heavy_vehicle',0):>4}", (0,   0, 255)),
            (f"  TOTAL         : {sum(counts.values()):>4}",          (255, 255, 255)),
        ]
        for row, (text, color) in enumerate(lines):
            cv2.putText(frame, text, (18, 30 + row * 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame
