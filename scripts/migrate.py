"""
scripts/migrate.py  –  simple Alembic wrapper
Creates / upgrades the database schema without editing alembic.ini manually.
"""

import sys, subprocess
from pathlib import Path

BASE = Path(__file__).parent.parent

def run(cmd):
    subprocess.run(cmd, cwd=BASE, check=True)

if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "upgrade"
    if action == "init":
        run(["alembic", "init", "alembic"])
        print("Alembic initialised. Edit alembic/env.py to point at your DB.")
    elif action == "revision":
        msg = sys.argv[2] if len(sys.argv) > 2 else "auto"
        run(["alembic", "revision", "--autogenerate", "-m", msg])
    elif action == "upgrade":
        run(["alembic", "upgrade", "head"])
    elif action == "downgrade":
        run(["alembic", "downgrade", "-1"])
    else:
        print(f"Unknown action: {action}")
        sys.exit(1)
