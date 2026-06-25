"""FastAPI dependency injection."""

from app.services.ingestion_service import IngestionService, get_ingestion_service
from app.services.rag_service import RAGService, get_rag_service


def ingestion_service() -> IngestionService:
  return get_ingestion_service()


def rag_service() -> RAGService:
  return get_rag_service()
