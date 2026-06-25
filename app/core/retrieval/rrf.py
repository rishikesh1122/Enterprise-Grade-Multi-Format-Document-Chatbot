"""Reciprocal Rank Fusion for multi-retriever result merging."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.core.vectorstore.pinecone_store import VectorMatch


@dataclass
class RankedResult:
  id: str
  content: str
  score: float
  metadata: dict[str, Any]
  rrf_score: float = 0.0


def reciprocal_rank_fusion(
  result_lists: list[list[VectorMatch]],
  k: int | None = None,
) -> list[RankedResult]:
  """
  Merge multiple ranked retrieval lists using RRF.
  score(d) = sum(1 / (k + rank_i(d))) for each list i where d appears.
  """
  settings = get_settings()
  rrf_k = k or settings.rrf_k
  scores: dict[str, float] = defaultdict(float)
  best_match: dict[str, VectorMatch] = {}

  for result_list in result_lists:
    for rank, match in enumerate(result_list, start=1):
      scores[match.id] += 1.0 / (rrf_k + rank)
      if match.id not in best_match or match.score > best_match[match.id].score:
        best_match[match.id] = match

  ranked = [
    RankedResult(
      id=doc_id,
      content=best_match[doc_id].content,
      score=best_match[doc_id].score,
      metadata=best_match[doc_id].metadata,
      rrf_score=rrf_score,
    )
    for doc_id, rrf_score in scores.items()
  ]
  ranked.sort(key=lambda r: r.rrf_score, reverse=True)
  return ranked


def keyword_search(
  query: str,
  corpus: list[VectorMatch],
  top_k: int,
) -> list[VectorMatch]:
  """Simple BM25-like keyword overlap for hybrid retrieval."""
  query_terms = set(query.lower().split())
  scored: list[tuple[float, VectorMatch]] = []

  for match in corpus:
    content_terms = set(match.content.lower().split())
    overlap = len(query_terms & content_terms)
    if overlap > 0:
      score = overlap / max(len(query_terms), 1)
      scored.append((score, match))

  scored.sort(key=lambda x: x[0], reverse=True)
  return [m for _, m in scored[:top_k]]
