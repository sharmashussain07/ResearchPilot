@echo off
cd /d %~dp0
if not exist .venv py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install -q -r requirements.txt
python -m alembic upgrade head
echo Open http://localhost:8000
python -m uvicorn app.main:app --reload --port 8000
