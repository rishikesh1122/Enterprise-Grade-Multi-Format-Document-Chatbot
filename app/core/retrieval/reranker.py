"""Cross-encoder re-ranking for retrieved chunks."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import structlog

from app.config import get_settings
from app.core.retrieval.rrf import RankedResult

logger = structlog.get_logger(__name__)


@dataclass
class RerankedResult:
  id: str
  content: str
  score: float
  metadata: dict[str, Any]
  original_score: float


@lru_cache(maxsize=1)
def _get_cross_encoder():
  try:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    logger.info("cross_encoder_loaded")
    return model
  except Exception as exc:
    logger.warning("cross_encoder_unavailable", reason=str(exc))
    return None


class CrossEncoderReranker:
  def rerank(
    self,
    query: str,
    candidates: list[RankedResult],
    top_k: int | None = None,
  ) -> list[RerankedResult]:
    settings = get_settings()
    top_k = top_k or settings.top_k_rerank

    if not candidates:
      return []

    model = _get_cross_encoder()
    if model is None:
      return self._fallback_rerank(candidates, top_k)

    pairs = [[query, c.content] for c in candidates]
    scores = model.predict(pairs)

    reranked = [
      RerankedResult(
        id=c.id,
        content=c.content,
        score=float(score),
        metadata=c.metadata,
        original_score=c.rrf_score,
      )
      for c, score in zip(candidates, scores, strict=True)
    ]
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked[:top_k]

  @staticmethod
  def _fallback_rerank(candidates: list[RankedResult], top_k: int) -> list[RerankedResult]:
    sorted_candidates = sorted(candidates, key=lambda c: c.rrf_score, reverse=True)
    return [
      RerankedResult(
        id=c.id,
        content=c.content,
        score=c.rrf_score,
        metadata=c.metadata,
        original_score=c.rrf_score,
      )
      for c in sorted_candidates[:top_k]
    ]
