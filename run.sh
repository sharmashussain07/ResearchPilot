#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r backend/requirements.txt
(cd backend && python -m alembic upgrade head)
echo "Open http://127.0.0.1:8000"
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
