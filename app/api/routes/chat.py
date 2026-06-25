"""Chat and RAG query endpoints."""

from fastapi import APIRouter, Depends

from app.api.deps import rag_service
from app.models.schemas import ChatRequest, ChatResponse, MetricsResponse
from app.services.metrics_service import get_metrics
from app.services.rag_service import RAGService
from app.utils.cache import ResponseCache

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
  request: ChatRequest,
  service: RAGService = Depends(rag_service),
) -> ChatResponse:
  return service.chat(request)


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics_endpoint() -> MetricsResponse:
  metrics = get_metrics()
  cache = ResponseCache()
  data = metrics.to_dict()
  data["cache_hit_rate"] = cache.hit_rate or data["cache_hit_rate"]
  return MetricsResponse(**data)
