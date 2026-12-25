from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy import inspect, text
from .db import engine
from . import routes_core, routes_research
app = FastAPI(title="ResearchPilot", version="1.0")
app.include_router(routes_core.router)
app.include_router(routes_research.router)


@app.on_event("startup")
def verify_database_migration():
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
        if "alembic_version" not in tables:
            raise RuntimeError(
                "The database is unmigrated. Run `python -m alembic upgrade head` "
                "before starting ResearchPilot."
            )
        version = connection.execute(text(
            "select version_num from alembic_version"
        )).scalar()
        if version != "20261225_06":
            raise RuntimeError(
                "The database is unmigrated. Run `python -m alembic upgrade head` "
                "before starting ResearchPilot."
            )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "img-src 'self' data: https:; connect-src 'self'; "
            "font-src 'self' https://fonts.gstatic.com; "
            "object-src 'none'; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response


app.add_middleware(SecurityHeadersMiddleware)

FRONTEND = Path(__file__).resolve().parent.parent.parent / "frontend"
app.mount("/css", StaticFiles(directory=FRONTEND / "css"), name="css")
app.mount("/js", StaticFiles(directory=FRONTEND / "js"), name="js")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
