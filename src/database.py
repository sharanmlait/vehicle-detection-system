"""
src/database.py  –  SQLAlchemy models + all DB helper functions
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger
from sqlalchemy import (
    JSON, Column, DateTime, Float, ForeignKey,
    Integer, String, Text, create_engine, event, text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


# ─────────────────────────────────────────────
#  Base & Engine
# ─────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


def _get_engine():
    engine = create_engine(
        cfg.DATABASE_URL,
        connect_args={"check_same_thread": False} if "sqlite" in cfg.DATABASE_URL else {},
        echo=False,
    )
    # Enable WAL mode for SQLite – much better concurrent read performance
    if "sqlite" in cfg.DATABASE_URL:
        @event.listens_for(engine, "connect")
        def _set_wal(conn, _):
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
    return engine


engine       = _get_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


# ─────────────────────────────────────────────
#  ORM Models
# ─────────────────────────────────────────────
class ProcessingSession(Base):
    """One row per video file processed."""
    __tablename__ = "processing_sessions"

    id                = Column(Integer, primary_key=True, index=True)
    video_path        = Column(String(512), nullable=False)
    video_filename    = Column(String(256))
    start_time        = Column(DateTime, default=datetime.utcnow)
    end_time          = Column(DateTime, nullable=True)
    total_frames      = Column(Integer, default=0)
    processed_frames  = Column(Integer, default=0)
    video_fps         = Column(Float, default=0.0)
    video_duration_s  = Column(Float, default=0.0)
    status            = Column(String(32), default="pending")   # pending/running/done/error
    error_message     = Column(Text, nullable=True)

    vehicles = relationship("DetectedVehicle", back_populates="session", cascade="all, delete")
    counts   = relationship("VehicleCount",    back_populates="session", cascade="all, delete")

    def __repr__(self):
        return f"<Session id={self.id} file={self.video_filename} status={self.status}>"


class DetectedVehicle(Base):
    """One row per unique vehicle track that crossed the counting line."""
    __tablename__ = "detected_vehicles"

    id                = Column(Integer, primary_key=True, index=True)
    session_id        = Column(Integer, ForeignKey("processing_sessions.id"), nullable=False, index=True)
    track_id          = Column(Integer, nullable=False)          # ByteTrack ID
    vehicle_type      = Column(String(32), nullable=False)       # two_wheeler / four_wheeler / heavy_vehicle
    coco_class_name   = Column(String(32))                       # car / motorcycle / truck …
    number_plate      = Column(String(32), nullable=True)        # OCR result
    plate_confidence  = Column(Float, nullable=True)
    plate_image_path  = Column(String(512), nullable=True)       # saved crop
    detection_confidence = Column(Float)
    frame_number      = Column(Integer)
    entry_timestamp   = Column(DateTime, default=datetime.utcnow)
    bbox_x1           = Column(Integer)
    bbox_y1           = Column(Integer)
    bbox_x2           = Column(Integer)
    bbox_y2           = Column(Integer)
    extra_meta        = Column(JSON, nullable=True)              # reserved for future use

    session = relationship("ProcessingSession", back_populates="vehicles")

    def to_dict(self):
        return {
            "id":                   self.id,
            "session_id":           self.session_id,
            "track_id":             self.track_id,
            "vehicle_type":         self.vehicle_type,
            "coco_class_name":      self.coco_class_name,
            "number_plate":         self.number_plate,
            "plate_confidence":     self.plate_confidence,
            "plate_image_path":     self.plate_image_path,
            "detection_confidence": self.detection_confidence,
            "frame_number":         self.frame_number,
            "entry_timestamp":      self.entry_timestamp.isoformat() if self.entry_timestamp else None,
            "bbox":                 [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
        }


class VehicleCount(Base):
    """Periodic snapshots of cumulative counts (written every N frames)."""
    __tablename__ = "vehicle_counts"

    id                   = Column(Integer, primary_key=True, index=True)
    session_id           = Column(Integer, ForeignKey("processing_sessions.id"), nullable=False, index=True)
    timestamp            = Column(DateTime, default=datetime.utcnow)
    frame_number         = Column(Integer)
    video_time_seconds   = Column(Float)
    two_wheeler_count    = Column(Integer, default=0)
    four_wheeler_count   = Column(Integer, default=0)
    heavy_vehicle_count  = Column(Integer, default=0)
    total_count          = Column(Integer, default=0)

    session = relationship("ProcessingSession", back_populates="counts")

    def to_dict(self):
        return {
            "id":                  self.id,
            "session_id":          self.session_id,
            "timestamp":           self.timestamp.isoformat(),
            "frame_number":        self.frame_number,
            "video_time_seconds":  self.video_time_seconds,
            "two_wheeler":         self.two_wheeler_count,
            "four_wheeler":        self.four_wheeler_count,
            "heavy_vehicle":       self.heavy_vehicle_count,
            "total":               self.total_count,
        }


# ─────────────────────────────────────────────
#  DB initialisation
# ─────────────────────────────────────────────
def init_db():
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialised → {}", cfg.DATABASE_URL)


# ─────────────────────────────────────────────
#  Helper functions used by the pipeline
# ─────────────────────────────────────────────
def create_session_record(video_path: str, total_frames: int, fps: float, duration: float) -> int:
    with SessionLocal() as db:
        rec = ProcessingSession(
            video_path       = video_path,
            video_filename   = Path(video_path).name,
            total_frames     = total_frames,
            video_fps        = fps,
            video_duration_s = duration,
            status           = "running",
            start_time       = datetime.utcnow(),
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        logger.info("Created session #{} for '{}'", rec.id, rec.video_filename)
        return rec.id


def finalise_session(session_id: int, processed_frames: int, status: str = "done", error: str = None):
    with SessionLocal() as db:
        rec = db.get(ProcessingSession, session_id)
        if rec:
            rec.end_time        = datetime.utcnow()
            rec.processed_frames = processed_frames
            rec.status          = status
            rec.error_message   = error
            db.commit()
            logger.info("Session #{} finalised → {}", session_id, status)


def insert_vehicle(
    session_id: int,
    track_id: int,
    vehicle_type: str,
    coco_class_name: str,
    detection_confidence: float,
    frame_number: int,
    bbox: list[int],
    number_plate: Optional[str] = None,
    plate_confidence: Optional[float] = None,
    plate_image_path: Optional[str] = None,
) -> int:
    with SessionLocal() as db:
        v = DetectedVehicle(
            session_id           = session_id,
            track_id             = track_id,
            vehicle_type         = vehicle_type,
            coco_class_name      = coco_class_name,
            detection_confidence = detection_confidence,
            frame_number         = frame_number,
            entry_timestamp      = datetime.utcnow(),
            bbox_x1              = int(bbox[0]),
            bbox_y1              = int(bbox[1]),
            bbox_x2              = int(bbox[2]),
            bbox_y2              = int(bbox[3]),
            number_plate         = number_plate,
            plate_confidence     = plate_confidence,
            plate_image_path     = plate_image_path,
        )
        db.add(v)
        db.commit()
        db.refresh(v)
        return v.id


def upsert_count_snapshot(
    session_id: int,
    frame_number: int,
    video_time_s: float,
    counts: dict,
):
    with SessionLocal() as db:
        snap = VehicleCount(
            session_id          = session_id,
            frame_number        = frame_number,
            video_time_seconds  = video_time_s,
            two_wheeler_count   = counts.get("two_wheeler", 0),
            four_wheeler_count  = counts.get("four_wheeler", 0),
            heavy_vehicle_count = counts.get("heavy_vehicle", 0),
            total_count         = sum(counts.values()),
        )
        db.add(snap)
        db.commit()


# ─────────────────────────────────────────────
#  Dashboard queries
# ─────────────────────────────────────────────
def get_all_sessions():
    with SessionLocal() as db:
        rows = db.query(ProcessingSession).order_by(ProcessingSession.start_time.desc()).all()
        return [
            {
                "id":             r.id,
                "filename":       r.video_filename,
                "status":         r.status,
                "start_time":     r.start_time.isoformat() if r.start_time else None,
                "end_time":       r.end_time.isoformat()   if r.end_time   else None,
                "total_frames":   r.total_frames,
                "duration_s":     r.video_duration_s,
            }
            for r in rows
        ]


def get_session_summary(session_id: int) -> dict:
    with SessionLocal() as db:
        rec = db.get(ProcessingSession, session_id)
        if not rec:
            return {}
        vehicles = db.query(DetectedVehicle).filter_by(session_id=session_id).all()
        two   = sum(1 for v in vehicles if v.vehicle_type == "two_wheeler")
        four  = sum(1 for v in vehicles if v.vehicle_type == "four_wheeler")
        heavy = sum(1 for v in vehicles if v.vehicle_type == "heavy_vehicle")
        with_plate = [v for v in vehicles if v.number_plate]
        return {
            "session": {"id": rec.id, "video_filename": rec.video_filename, "video_path": rec.video_path, "status": rec.status, "start_time": rec.start_time.isoformat() if rec.start_time else None, "end_time": rec.end_time.isoformat() if rec.end_time else None, "total_frames": rec.total_frames, "processed_frames": rec.processed_frames, "video_fps": rec.video_fps, "video_duration_s": rec.video_duration_s, "error_message": rec.error_message},
            "two_wheeler":      two,
            "four_wheeler":     four,
            "heavy_vehicle":    heavy,
            "total":            two + four + heavy,
            "plates_detected":  len(with_plate),
            "vehicles":         [v.to_dict() for v in vehicles],
        }


def get_timeline(session_id: int) -> list[dict]:
    with SessionLocal() as db:
        rows = (
            db.query(VehicleCount)
            .filter_by(session_id=session_id)
            .order_by(VehicleCount.frame_number)
            .all()
        )
        return [r.to_dict() for r in rows]
