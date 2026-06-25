"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app

from app import __version__
from app.api.routes import chat, documents, health
from app.config import get_settings
from app.logging_config import setup_logging

logger = structlog.get_logger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
  settings = get_settings()
  settings.upload_dir.mkdir(parents=True, exist_ok=True)
  logger.info(
    "application_starting",
    env=settings.app_env,
    version=__version__,
  )
  yield
  logger.info("application_shutdown")


def create_app() -> FastAPI:
  setup_logging()
  settings = get_settings()

  app = FastAPI(
    title=settings.app_name,
    description="Enterprise-grade multi-format document RAG chatbot",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
  )

  app.add_middleware(
    CORSMiddleware,
    allow_origins=[
      "http://localhost:5173",
      "http://127.0.0.1:5173",
      "http://localhost:8000",
      "http://127.0.0.1:8000",
      *(["*"] if settings.debug else []),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
  )

  prefix = settings.api_prefix
  app.include_router(health.router, prefix=prefix)
  app.include_router(documents.router, prefix=prefix)
  app.include_router(chat.router, prefix=prefix)

  if settings.metrics_enabled:
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

  if FRONTEND_DIR.exists():
    assets_dir = FRONTEND_DIR / "assets"
    if assets_dir.exists():
      app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    @app.get("/")
    async def serve_frontend_root():
      return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/app/{full_path:path}")
    async def serve_frontend_assets(full_path: str):
      file_path = FRONTEND_DIR / full_path
      if file_path.is_file():
        return FileResponse(file_path)
      raise HTTPException(status_code=404)

  return app


app = create_app()
