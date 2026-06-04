"""
dashboard/app.py  –  Flask web dashboard

Endpoints
---------
GET  /                        → dashboard home
GET  /api/sessions            → list all sessions
GET  /api/sessions/<id>       → session detail + vehicle list
GET  /api/sessions/<id>/timeline  → count-over-time data
GET  /api/sessions/<id>/vehicles  → paginated vehicle list
GET  /api/sessions/<id>/export    → download CSV export
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from flask import (
    Flask, abort, jsonify, render_template,
    request, send_file, send_from_directory,
)
from flask_cors import CORS
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from src import database as db

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

db.init_db()


# ─────────────────────────────────────────────
#  HTML Pages
# ─────────────────────────────────────────────
@app.route("/")
def index():
    sessions = db.get_all_sessions()
    return render_template("index.html", sessions=sessions)


@app.route("/session/<int:session_id>")
def session_detail(session_id: int):
    summary = db.get_session_summary(session_id)
    if not summary:
        abort(404)
    return render_template("session.html", summary=summary, session_id=session_id)


# ─────────────────────────────────────────────
#  REST API
# ─────────────────────────────────────────────
@app.route("/api/sessions")
def api_sessions():
    return jsonify(db.get_all_sessions())


@app.route("/api/sessions/<int:session_id>")
def api_session(session_id: int):
    summary = db.get_session_summary(session_id)
    if not summary:
        abort(404)
    # Don't send full vehicle list here (can be huge)
    summary.pop("vehicles", None)
    return jsonify(summary)


@app.route("/api/sessions/<int:session_id>/timeline")
def api_timeline(session_id: int):
    return jsonify(db.get_timeline(session_id))


@app.route("/api/sessions/<int:session_id>/vehicles")
def api_vehicles(session_id: int):
    page  = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 50))
    vtype = request.args.get("type")            # optional filter
    plate = request.args.get("plate")           # optional plate search

    from sqlalchemy.orm import sessionmaker
    from src.database import SessionLocal, DetectedVehicle

    with SessionLocal() as dbs:
        q = dbs.query(DetectedVehicle).filter_by(session_id=session_id)
        if vtype:
            q = q.filter(DetectedVehicle.vehicle_type == vtype)
        if plate:
            q = q.filter(DetectedVehicle.number_plate.ilike(f"%{plate}%"))
        total = q.count()
        rows  = q.order_by(DetectedVehicle.frame_number).offset((page - 1) * limit).limit(limit).all()

    return jsonify({
        "total": total,
        "page":  page,
        "limit": limit,
        "data":  [r.to_dict() for r in rows],
    })


@app.route("/api/sessions/<int:session_id>/export")
def api_export(session_id: int):
    """Export all vehicles for a session as CSV."""
    summary = db.get_session_summary(session_id)
    if not summary:
        abort(404)

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "id", "track_id", "vehicle_type", "coco_class_name",
            "number_plate", "plate_confidence", "detection_confidence",
            "frame_number", "entry_timestamp", "bbox",
        ],
    )
    writer.writeheader()
    for v in summary["vehicles"]:
        writer.writerow({
            "id":                   v["id"],
            "track_id":             v["track_id"],
            "vehicle_type":         v["vehicle_type"],
            "coco_class_name":      v["coco_class_name"],
            "number_plate":         v["number_plate"] or "",
            "plate_confidence":     v["plate_confidence"] or "",
            "detection_confidence": v["detection_confidence"],
            "frame_number":         v["frame_number"],
            "entry_timestamp":      v["entry_timestamp"],
            "bbox":                 str(v["bbox"]),
        })

    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"session_{session_id}_vehicles.csv",
    )


@app.route("/plates/<path:filename>")
def serve_plate_image(filename: str):
    """Serve saved plate crop images."""
    return send_from_directory(cfg.PLATES_DIR, filename)


# ─────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Starting dashboard on http://{}:{}", cfg.FLASK_HOST, cfg.FLASK_PORT)
    app.run(host=cfg.FLASK_HOST, port=cfg.FLASK_PORT, debug=cfg.FLASK_DEBUG)
