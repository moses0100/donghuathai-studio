"""FastAPI entrypoint for DonghuaThai Studio."""

from __future__ import annotations

import logging
import socket
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_editor import router as editor_router
from app.api.routes_jobs import router as jobs_router
from app.api.routes_settings import router as settings_router
from app.config import PROJECT_ROOT, ensure_data_dirs, env_settings, load_runtime_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("donghuathai")

STATIC_DIR = PROJECT_ROOT / "static"


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_data_dirs()
    load_runtime_settings()
    lan_ip = _get_lan_ip()
    logger.info("==========================================================")
    logger.info("  DonghuaThai Studio is running!")
    logger.info("  Local : http://127.0.0.1:%s", env_settings.port)
    logger.info("  LAN   : http://%s:%s", lan_ip, env_settings.port)
    logger.info("==========================================================")
    yield


app = FastAPI(
    title="DonghuaThai Studio",
    description="Local Web App for Context-Aware Chinese Donghua Thai Translation & Dubbing",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(settings_router)
app.include_router(jobs_router)
app.include_router(editor_router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "app": "DonghuaThai Studio"}
