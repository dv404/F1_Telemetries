"""Loopback dashboard. No arbitrary file, URL, executable or model inputs."""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock, Thread

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Desk
from .feeds import refresh
from .sessions import samples
from .simulation import Scenario
from .store import read

sync_lock = Lock()
trace_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.desk = Desk()
    app.state.last = -1000
    app.state.error = None
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
)


@app.middleware("http")
async def protect(request: Request, call_next):
    if request.method == "POST":
        if request.headers.get("origin", str(request.base_url).rstrip("/")) != str(
            request.base_url
        ).rstrip("/"):
            return JSONResponse({"detail": "Same origin required"}, 403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"detail": "JSON required"}, 415)
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > 8192:
            return JSONResponse({"detail": "Invalid size"}, 413)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/live")
def timing():
    from .live import snapshot

    return snapshot()


@app.get("/health")
def health():
    return {"ready": True, "running": sync_lock.locked(), "error": app.state.error}


@app.get("/api/replay")
def replay_report():
    from fastapi.responses import FileResponse

    from .store import STATIC

    report = read("replay-2026.json")
    if report:
        return report
    return FileResponse(STATIC / "replay-2026.json")


@app.get("/api/desk")
def desk(round: int = 0):
    try:
        return app.state.desk.view(round)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/scenario/{number}")
def simulate(number: int, scenario: Scenario):
    try:
        return app.state.desk.view(number, scenario)["forecast"]
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/session/{key}")
def session(key: int):
    if not any(x["key"] == key for x in app.state.desk.sessions):
        raise HTTPException(404, "Unknown session")
    return read(f"session-{key}.json")


@app.get("/api/trace/{key}/{number}")
def trace(key: int, number: int):
    data = session(key)
    driver = next((d for d in data["drivers"] if d["number"] == number), None)
    if not driver:
        raise HTTPException(404, "Unknown driver")
    try:
        with trace_lock:
            return samples(data, driver)
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            503, "Trace unavailable from OpenF1. Try again later."
        ) from exc


def rebuild():
    try:
        refresh()
        app.state.desk = Desk()
        app.state.error = None
    except Exception:
        logging.getLogger(__name__).exception("Could not rebuild")
        app.state.error = "Refresh failed, previous view retained"
    finally:
        sync_lock.release()


@app.post("/api/refresh")
def update():
    if time.monotonic() - app.state.last >= 180 and sync_lock.acquire(False):
        app.state.last = time.monotonic()
        Thread(target=rebuild, daemon=True).start()
    return health()


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parents[3] / "frontend", html=True),
)
