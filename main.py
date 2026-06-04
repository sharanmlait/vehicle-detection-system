from __future__ import annotations

import sys
from pathlib import Path

import click
from loguru import logger

LOG_DIR = Path("output/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}", level="INFO", colorize=True)
logger.add(str(LOG_DIR / "run_{time:YYYY-MM-DD}.log"), rotation="00:00", retention="14 days", level="DEBUG", encoding="utf-8")

@click.group()
def cli():
    """Vehicle Detection System for Petrol Pump Analytics"""
    pass

@cli.command()
@click.option("--video", "-v", required=True, help="Path to input video file")
@click.option("--skip-frames", "-s", default=None, type=int, help="Process every Nth frame")
@click.option("--device", "-d", default=None, help="cpu / cuda / mps")
@click.option("--no-video", is_flag=True, help="Skip annotated video output")
@click.option("--line-y", default=None, type=float, help="Counting line Y (0.0-1.0)")
def process(video, skip_frames, device, no_video, line_y):
    """Process a video file and detect/count vehicles."""
    import config as cfg
    from src.video_processor import VideoProcessor
    if skip_frames is not None: cfg.SKIP_FRAMES = skip_frames
    if device is not None: cfg.DEVICE = device
    if no_video: cfg.SAVE_ANNOTATED_VIDEO = False
    if line_y is not None: cfg.COUNT_LINE_Y_FRACTION = line_y
    video_path = Path(video)
    if not video_path.exists():
        logger.error("Video not found: {}", video)
        sys.exit(1)
    processor = VideoProcessor()
    session_id = processor.process(str(video_path))
    from src.database import get_session_summary
    summary = get_session_summary(session_id)
    click.echo(f"\n  Session #{session_id} complete")
    click.echo(f"  Two-wheelers   : {summary.get('two_wheeler', 0)}")
    click.echo(f"  Four-wheelers  : {summary.get('four_wheeler', 0)}")
    click.echo(f"  Heavy vehicles : {summary.get('heavy_vehicle', 0)}")
    click.echo(f"  TOTAL          : {summary.get('total', 0)}")
    click.echo(f"  Plates detected: {summary.get('plates_detected', 0)}")
    click.echo(f"  Dashboard -> http://localhost:5000/session/{session_id}")

@cli.command()
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=5000, type=int)
@click.option("--debug", is_flag=True)
def dashboard(host, port, debug):
    """Launch the web dashboard."""
    import config as cfg
    cfg.FLASK_HOST = host
    cfg.FLASK_PORT = port
    cfg.FLASK_DEBUG = debug
    click.echo(f"\n  Dashboard at http://localhost:{port}\n")
    from dashboard.app import app
    app.run(host=host, port=port, debug=debug)

@cli.command("list-sessions")
def list_sessions():
    """List all processing sessions."""
    from src.database import init_db, get_all_sessions
    init_db()
    sessions = get_all_sessions()
    if not sessions:
        click.echo("No sessions found.")
        return
    click.echo(f"\n{'ID':>4}  {'File':<30}  {'Status':<10}  {'Started'}")
    click.echo("-" * 70)
    for s in sessions:
        ts = (s.get("start_time") or "")[:19].replace("T", " ")
        click.echo(f"{s['id']:>4}  {s['filename']:<30}  {s['status']:<10}  {ts}")

@cli.command()
@click.option("--session", "-s", required=True, type=int)
@click.option("--output", "-o", default=None)
def report(session, output):
    """Print summary report for a session."""
    from src.database import init_db, get_session_summary
    import csv
    init_db()
    summary = get_session_summary(session)
    if not summary:
        click.echo(f"Session {session} not found.")
        return
    click.echo(f"\n  File        : {summary['session'].get('video_filename','')}")
    click.echo(f"  Two-Wheeler : {summary['two_wheeler']}")
    click.echo(f"  Four-Wheeler: {summary['four_wheeler']}")
    click.echo(f"  Heavy       : {summary['heavy_vehicle']}")
    click.echo(f"  Total       : {summary['total']}")
    click.echo(f"  Plates      : {summary['plates_detected']}")
    if output:
        with open(output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id","track_id","vehicle_type","coco_class_name","number_plate","plate_confidence","detection_confidence","frame_number","entry_timestamp"])
            writer.writeheader()
            for v in summary["vehicles"]:
                writer.writerow({k: v.get(k,"") for k in writer.fieldnames})
        click.echo(f"  CSV exported -> {output}")

@cli.command("db-init")
def db_init():
    """Initialise the database schema."""
    from src.database import init_db
    init_db()
    click.echo("Database initialised.")

if __name__ == "__main__":
    cli()
