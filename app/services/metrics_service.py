"""RAG performance metrics tracking."""

import time
from dataclasses import dataclass, field
from threading import Lock

import structlog

logger = structlog.get_logger(__name__)

# Approximate cost per 1K tokens (USD) for benchmarking
MODEL_COSTS = {
  "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
  "gpt-4o": {"input": 0.0025, "output": 0.01},
  "claude-3-5-haiku-latest": {"input": 0.0008, "output": 0.004},
  "llama3.2": {"input": 0.0, "output": 0.0},
}


@dataclass
class QueryMetric:
  query: str
  latency_ms: float
  model: str
  num_sources: int
  cached: bool = False
  relevance_scores: list[float] = field(default_factory=list)


class MetricsCollector:
  _instance: "MetricsCollector | None" = None
  _lock = Lock()

  def __new__(cls) -> "MetricsCollector":
    with cls._lock:
      if cls._instance is None:
        cls._instance = super().__new__(cls)
        cls._instance._initialized = False
      return cls._instance

  def __init__(self) -> None:
    if self._initialized:
      return
    self._queries: list[QueryMetric] = []
    self._document_count = 0
    self._initialized = True

  def record_query(self, metric: QueryMetric) -> None:
    self._queries.append(metric)
    logger.info(
      "query_metric",
      latency_ms=metric.latency_ms,
      model=metric.model,
      cached=metric.cached,
    )

  def increment_documents(self, count: int = 1) -> None:
    self._document_count += count

  def decrement_documents(self, count: int = 1) -> None:
    self._document_count = max(0, self._document_count - count)

  @property
  def total_queries(self) -> int:
    return len(self._queries)

  @property
  def total_documents(self) -> int:
    return self._document_count

  @property
  def avg_latency_ms(self) -> float:
    if not self._queries:
      return 0.0
    return sum(q.latency_ms for q in self._queries) / len(self._queries)

  @property
  def cache_hit_rate(self) -> float:
    if not self._queries:
      return 0.0
    hits = sum(1 for q in self._queries if q.cached)
    return hits / len(self._queries)

  def precision_at_k(self, k: int = 5) -> float | None:
    """Compute average precision@k from relevance scores when available."""
    scored = [q for q in self._queries if q.relevance_scores]
    if not scored:
      return None
    precisions = []
    for q in scored:
      top_k = q.relevance_scores[:k]
      if top_k:
        precisions.append(sum(1 for s in top_k if s >= 0.5) / len(top_k))
    return sum(precisions) / len(precisions) if precisions else None

  def estimated_cost_usd(self) -> float:
    total = 0.0
    for q in self._queries:
      if q.cached:
        continue
      costs = MODEL_COSTS.get(q.model, {"input": 0.001, "output": 0.002})
      # Rough estimate: ~500 input tokens, ~200 output tokens per query
      total += (500 / 1000) * costs["input"] + (200 / 1000) * costs["output"]
    return round(total, 6)

  def to_dict(self) -> dict:
    return {
      "precision_at_k": self.precision_at_k(),
      "recall": None,
      "avg_latency_ms": round(self.avg_latency_ms, 2),
      "total_queries": self.total_queries,
      "total_documents": self.total_documents,
      "cache_hit_rate": round(self.cache_hit_rate, 4),
      "estimated_cost_usd": self.estimated_cost_usd(),
    }


class LatencyTimer:
  def __init__(self) -> None:
    self._start: float = 0.0
    self.elapsed_ms: float = 0.0

  def __enter__(self) -> "LatencyTimer":
    self._start = time.perf_counter()
    return self

  def __exit__(self, *args: object) -> None:
    self.elapsed_ms = (time.perf_counter() - self._start) * 1000


def get_metrics() -> MetricsCollector:
  return MetricsCollector()
