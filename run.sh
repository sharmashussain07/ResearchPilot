#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -m alembic upgrade head
echo "Open http://localhost:8000"
uvicorn app.main:app --reload --port 8000
