"""
tests/test_database.py  –  Basic DB smoke tests (no GPU needed)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Override to in-memory SQLite for tests
import config as cfg
cfg.DATABASE_URL = "sqlite:///:memory:"

from src.database import (
    Base, engine, init_db, create_session_record,
    insert_vehicle, upsert_count_snapshot,
    get_session_summary, get_timeline, finalise_session,
)

@pytest.fixture(autouse=True)
def fresh_db():
    """Re-create schema before each test."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def test_create_session():
    sid = create_session_record("video.mp4", 1000, 25.0, 40.0)
    assert sid == 1


def test_insert_vehicle():
    sid = create_session_record("video.mp4", 1000, 25.0, 40.0)
    vid = insert_vehicle(
        session_id=sid, track_id=7, vehicle_type="two_wheeler",
        coco_class_name="motorcycle", detection_confidence=0.91,
        frame_number=100, bbox=[10, 20, 80, 120],
        number_plate="MH12AB1234", plate_confidence=0.87,
    )
    assert vid == 1


def test_session_summary():
    sid = create_session_record("test.mp4", 500, 25.0, 20.0)
    insert_vehicle(sid, 1, "two_wheeler",   "motorcycle", 0.9, 10, [0,0,50,80])
    insert_vehicle(sid, 2, "four_wheeler",  "car",        0.88, 20, [0,0,120,90], number_plate="DL01CA0001")
    insert_vehicle(sid, 3, "heavy_vehicle", "truck",      0.75, 30, [0,0,200,150])
    finalise_session(sid, 100)

    s = get_session_summary(sid)
    assert s["two_wheeler"]     == 1
    assert s["four_wheeler"]    == 1
    assert s["heavy_vehicle"]   == 1
    assert s["total"]           == 3
    assert s["plates_detected"] == 1


def test_count_snapshot():
    sid = create_session_record("test.mp4", 1000, 25.0, 40.0)
    upsert_count_snapshot(sid, 100, 4.0, {"two_wheeler": 3, "four_wheeler": 1, "heavy_vehicle": 0})
    upsert_count_snapshot(sid, 200, 8.0, {"two_wheeler": 5, "four_wheeler": 2, "heavy_vehicle": 1})
    timeline = get_timeline(sid)
    assert len(timeline) == 2
    assert timeline[0]["two_wheeler"] == 3
    assert timeline[1]["total"] == 8


def test_classifier():
    from src.detector import VehicleDetector
    assert VehicleDetector.classify(3)  == "two_wheeler"   # motorcycle
    assert VehicleDetector.classify(2)  == "four_wheeler"  # car
    assert VehicleDetector.classify(7)  == "heavy_vehicle" # truck
    assert VehicleDetector.classify(99) == "other"
