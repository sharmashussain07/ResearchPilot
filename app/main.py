from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .db import Base, engine
from . import routes_core, routes_research

Base.metadata.create_all(engine)
app = FastAPI(title="ResearchPilot", version="1.0")
app.include_router(routes_core.router)
app.include_router(routes_research.router)

WEB = Path(__file__).resolve().parent.parent / "web"
app.mount("/css", StaticFiles(directory=WEB / "css"), name="css")
app.mount("/js", StaticFiles(directory=WEB / "js"), name="js")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")
