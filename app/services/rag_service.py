"""End-to-end RAG query orchestration."""

import structlog

from app.config import get_settings
from app.core.embeddings.embedder import get_embedder
from app.core.llm.chain import RAGChain
from app.core.retrieval.reranker import CrossEncoderReranker
from app.core.retrieval.rrf import keyword_search, reciprocal_rank_fusion
from app.core.vectorstore.pinecone_store import VectorMatch
from app.models.schemas import ChatRequest, ChatResponse, LLMTier, SourceChunk
from app.services.ingestion_service import get_ingestion_service
from app.services.metrics_service import LatencyTimer, QueryMetric, get_metrics
from app.utils.cache import ResponseCache

logger = structlog.get_logger(__name__)


class RAGService:
  _instance: "RAGService | None" = None

  def __new__(cls) -> "RAGService":
    if cls._instance is None:
      cls._instance = super().__new__(cls)
      cls._instance._initialized = False
    return cls._instance

  def __init__(self) -> None:
    if self._initialized:
      return
    settings = get_settings()
    self._embedder = get_embedder(settings)
    self._ingestion = get_ingestion_service()
    self._reranker = CrossEncoderReranker()
    self._rag_chain = RAGChain()
    self._cache = ResponseCache()
    self._initialized = True

  def _build_corpus_for_keyword(self, document_ids: list[str] | None) -> list[VectorMatch]:
    """Build a lightweight corpus from stored document chunks for keyword retrieval."""
    corpus: list[VectorMatch] = []
    for doc in self._ingestion.list_documents():
      if doc.status.value != "completed":
        continue
      if document_ids and doc.document_id not in document_ids:
        continue
      # Re-embed a placeholder query to get semantic matches as corpus proxy
      # In production, maintain a separate keyword index
      pass
    return corpus

  def retrieve(
    self,
    query: str,
    document_ids: list[str] | None = None,
    top_k: int | None = None,
  ) -> list[SourceChunk]:
    settings = get_settings()
    top_k = top_k or settings.top_k_rerank
    retrieval_k = settings.top_k_retrieval

    query_vector = self._embedder.embed_query(query)
    semantic_results = self._ingestion.vector_store.semantic_search(
      query_vector, retrieval_k, document_ids
    )

    # Hybrid: semantic + keyword via RRF
    keyword_results: list[VectorMatch] = []
    if semantic_results:
      keyword_results = keyword_search(query, semantic_results, retrieval_k)

    fused = reciprocal_rank_fusion([semantic_results, keyword_results] if keyword_results else [semantic_results])
    reranked = self._reranker.rerank(query, fused, top_k=top_k)

    sources = [
      SourceChunk(
        document_id=r.metadata.get("document_id", ""),
        chunk_id=r.id,
        content=r.content,
        score=r.score,
        metadata=r.metadata,
      )
      for r in reranked
    ]
    return sources[:top_k]

  def chat(self, request: ChatRequest) -> ChatResponse:
    if request.use_cache:
      cached = self._cache.get_chat_response(
        request.query, request.document_ids, request.top_k
      )
      if cached:
        get_metrics().record_query(
          QueryMetric(
            query=request.query,
            latency_ms=cached.get("latency_ms", 0),
            model=cached.get("llm_model", "cached"),
            num_sources=len(cached.get("sources", [])),
            cached=True,
          )
        )
        return ChatResponse.model_validate({**cached, "cached": True})

    with LatencyTimer() as timer:
      sources = self.retrieve(request.query, request.document_ids, request.top_k)
      context_chunks = [s.content for s in sources]
      answer, model_name = self._rag_chain.generate(
        request.query,
        context_chunks,
        request.llm_tier or LLMTier.AUTO,
      )

    response = ChatResponse(
      answer=answer,
      sources=sources,
      llm_model=model_name,
      latency_ms=round(timer.elapsed_ms, 2),
      cached=False,
    )

    if request.use_cache:
      self._cache.set_chat_response(
        request.query,
        request.document_ids,
        request.top_k,
        response.model_dump(),
      )

    get_metrics().record_query(
      QueryMetric(
        query=request.query,
        latency_ms=timer.elapsed_ms,
        model=model_name,
        num_sources=len(sources),
        relevance_scores=[s.score for s in sources],
      )
    )
    return response


def get_rag_service() -> RAGService:
  return RAGService()
