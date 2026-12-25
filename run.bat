@echo off
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install -q -r backend\requirements.txt
pushd backend
python -m alembic upgrade head
popd
echo Open http://127.0.0.1:8000
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
