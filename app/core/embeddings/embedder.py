"""Embedding generation via OpenAI or Cohere."""

from abc import ABC, abstractmethod

import structlog

from app.config import Settings, get_settings

logger = structlog.get_logger(__name__)


class BaseEmbedder(ABC):
  @abstractmethod
  def embed_texts(self, texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of texts."""

  @abstractmethod
  def embed_query(self, query: str) -> list[float]:
    """Generate embedding for a single query."""


class OpenAIEmbedder(BaseEmbedder):
  def __init__(self, settings: Settings) -> None:
    from openai import OpenAI

    if not settings.openai_api_key:
      raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
    self._client = OpenAI(api_key=settings.openai_api_key)
    self._model = settings.openai_embedding_model

  def embed_texts(self, texts: list[str]) -> list[list[float]]:
    if not texts:
      return []
    response = self._client.embeddings.create(input=texts, model=self._model)
    return [item.embedding for item in response.data]

  def embed_query(self, query: str) -> list[float]:
    return self.embed_texts([query])[0]


class CohereEmbedder(BaseEmbedder):
  def __init__(self, settings: Settings) -> None:
    import cohere

    if not settings.cohere_api_key:
      raise ValueError("COHERE_API_KEY is required for Cohere embeddings")
    self._client = cohere.ClientV2(api_key=settings.cohere_api_key)
    self._model = settings.cohere_embedding_model

  def embed_texts(self, texts: list[str]) -> list[list[float]]:
    if not texts:
      return []
    response = self._client.embed(
      texts=texts,
      model=self._model,
      input_type="search_document",
      embedding_types=["float"],
    )
    return response.embeddings.float  # type: ignore[union-attr]

  def embed_query(self, query: str) -> list[float]:
    response = self._client.embed(
      texts=[query],
      model=self._model,
      input_type="search_query",
      embedding_types=["float"],
    )
    return response.embeddings.float[0]  # type: ignore[union-attr]


class MockEmbedder(BaseEmbedder):
  """Deterministic local embedder for development without API keys."""

  def __init__(self, dimension: int = 1536) -> None:
    self._dimension = dimension
    logger.warning("using_mock_embedder", dimension=dimension)

  def _hash_embed(self, text: str) -> list[float]:
    import hashlib

    import numpy as np

    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    vec = rng.standard_normal(self._dimension).astype(np.float32)
    vec /= np.linalg.norm(vec) + 1e-10
    return vec.tolist()

  def embed_texts(self, texts: list[str]) -> list[list[float]]:
    return [self._hash_embed(t) for t in texts]

  def embed_query(self, query: str) -> list[float]:
    return self._hash_embed(query)


def get_embedder(settings: Settings | None = None) -> BaseEmbedder:
  settings = settings or get_settings()
  try:
    if settings.embedding_provider == "cohere" and settings.cohere_api_key:
      return CohereEmbedder(settings)
    if settings.openai_api_key:
      return OpenAIEmbedder(settings)
  except ValueError as exc:
    logger.warning("embedder_fallback", reason=str(exc))
  return MockEmbedder(settings.embedding_dimension)
