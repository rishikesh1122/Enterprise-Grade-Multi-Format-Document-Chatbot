"""Health check endpoints."""

from fastapi import APIRouter

from app import __version__
from app.config import get_settings
from app.models.schemas import HealthResponse
from app.services.ingestion_service import get_ingestion_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
  settings = get_settings()
  ingestion = get_ingestion_service()

  services = {
    "api": "healthy",
    "vector_store": ingestion.vector_store.backend,
    "embedding_provider": settings.embedding_provider,
  }

  if settings.pinecone_api_key:
    services["pinecone"] = "configured"
  else:
    services["pinecone"] = "not_configured"

  if settings.openai_api_key:
    services["openai"] = "configured"
  else:
    services["openai"] = "not_configured"

  return HealthResponse(
    status="healthy",
    version=__version__,
    services=services,
  )


@router.get("/ready")
async def readiness() -> dict[str, str]:
  return {"status": "ready"}
