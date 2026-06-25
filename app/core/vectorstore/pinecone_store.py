"""Pinecone vector store with in-memory fallback."""

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import structlog

from app.config import Settings, get_settings
from app.core.embeddings.embedder import BaseEmbedder, get_embedder

logger = structlog.get_logger(__name__)


@dataclass
class VectorMatch:
  id: str
  score: float
  metadata: dict[str, Any]
  content: str


class InMemoryVectorStore:
  """Fallback store for local development without Pinecone."""

  def __init__(self, cache_path: Path | None = None) -> None:
    self._vectors: dict[str, np.ndarray] = {}
    self._metadata: dict[str, dict[str, Any]] = {}
    self._cache_path = cache_path
    if self._cache_path:
      self._load()
    logger.info("in_memory_vector_store_initialized", vectors=len(self._vectors))

  def count(self) -> int:
    return len(self._vectors)

  def _load(self) -> None:
    if not self._cache_path or not self._cache_path.exists():
      return
    try:
      with self._cache_path.open("rb") as f:
        data = pickle.load(f)
      self._vectors = {
        k: np.array(v, dtype=np.float32) for k, v in data.get("vectors", {}).items()
      }
      self._metadata = data.get("metadata", {})
      logger.info("vector_cache_loaded", vectors=len(self._vectors))
    except Exception as exc:
      logger.warning("vector_cache_load_failed", error=str(exc))

  def _save(self) -> None:
    if not self._cache_path:
      return
    try:
      self._cache_path.parent.mkdir(parents=True, exist_ok=True)
      data = {
        "vectors": {k: v.tolist() for k, v in self._vectors.items()},
        "metadata": self._metadata,
      }
      with self._cache_path.open("wb") as f:
        pickle.dump(data, f)
    except Exception as exc:
      logger.warning("vector_cache_save_failed", error=str(exc))

  def upsert(
    self,
    vectors: list[tuple[str, list[float], dict[str, Any]]],
    namespace: str = "default",
  ) -> int:
    for vec_id, values, meta in vectors:
      key = f"{namespace}:{vec_id}"
      self._vectors[key] = np.array(values, dtype=np.float32)
      self._metadata[key] = meta
    self._save()
    return len(vectors)

  def query(
    self,
    vector: list[float],
    top_k: int = 10,
    namespace: str = "default",
    filter_dict: dict[str, Any] | None = None,
  ) -> list[VectorMatch]:
    query_vec = np.array(vector, dtype=np.float32)
    query_norm = np.linalg.norm(query_vec) + 1e-10
    results: list[VectorMatch] = []

    for key, stored in self._vectors.items():
      if not key.startswith(f"{namespace}:"):
        continue
      meta = self._metadata[key]
      if filter_dict and not self._matches_filter(meta, filter_dict):
        continue
      score = float(np.dot(query_vec, stored) / (query_norm * np.linalg.norm(stored) + 1e-10))
      results.append(
        VectorMatch(
          id=key.split(":", 1)[1],
          score=score,
          metadata=meta,
          content=meta.get("content", ""),
        )
      )

    results.sort(key=lambda m: m.score, reverse=True)
    return results[:top_k]

  def delete(self, ids: list[str], namespace: str = "default") -> None:
    for vec_id in ids:
      key = f"{namespace}:{vec_id}"
      self._vectors.pop(key, None)
      self._metadata.pop(key, None)
    self._save()

  def delete_by_document(self, document_id: str, namespace: str = "default") -> int:
    to_delete = [
      key
      for key, meta in self._metadata.items()
      if key.startswith(f"{namespace}:") and meta.get("document_id") == document_id
    ]
    for key in to_delete:
      self._vectors.pop(key, None)
      self._metadata.pop(key, None)
    self._save()
    return len(to_delete)

  @staticmethod
  def _matches_filter(meta: dict[str, Any], filter_dict: dict[str, Any]) -> bool:
    for key, value in filter_dict.items():
      if key == "document_id" and isinstance(value, dict) and "$in" in value:
        if meta.get("document_id") not in value["$in"]:
          return False
      elif meta.get(key) != value:
        return False
    return True


class PineconeVectorStore:
  def __init__(self, settings: Settings, embedder: BaseEmbedder | None = None) -> None:
    from pinecone import Pinecone, ServerlessSpec

    if not settings.pinecone_api_key:
      raise ValueError("PINECONE_API_KEY is required")

    self._settings = settings
    self._embedder = embedder or get_embedder(settings)
    self._namespace = settings.pinecone_namespace
    self._pc = Pinecone(api_key=settings.pinecone_api_key)

    existing = [idx.name for idx in self._pc.list_indexes()]
    if settings.pinecone_index_name not in existing:
      logger.info("creating_pinecone_index", name=settings.pinecone_index_name)
      self._pc.create_index(
        name=settings.pinecone_index_name,
        dimension=settings.embedding_dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
      )

    self._index = self._pc.Index(settings.pinecone_index_name)

  def upsert(
    self,
    vectors: list[tuple[str, list[float], dict[str, Any]]],
    namespace: str | None = None,
  ) -> int:
    ns = namespace or self._namespace
    records = [
      {"id": vid, "values": vals, "metadata": {**meta, "content": meta.get("content", "")[:1000]}}
      for vid, vals, meta in vectors
    ]
    self._index.upsert(vectors=records, namespace=ns)
    return len(records)

  def query(
    self,
    vector: list[float],
    top_k: int = 10,
    namespace: str | None = None,
    filter_dict: dict[str, Any] | None = None,
  ) -> list[VectorMatch]:
    ns = namespace or self._namespace
    response = self._index.query(
      vector=vector,
      top_k=top_k,
      namespace=ns,
      filter=filter_dict,
      include_metadata=True,
    )
    return [
      VectorMatch(
        id=m.id,
        score=m.score or 0.0,
        metadata=dict(m.metadata or {}),
        content=(m.metadata or {}).get("content", ""),
      )
      for m in response.matches
    ]

  def delete(self, ids: list[str], namespace: str | None = None) -> None:
    ns = namespace or self._namespace
    self._index.delete(ids=ids, namespace=ns)

  def delete_by_document(self, document_id: str, namespace: str | None = None) -> int:
    ns = namespace or self._namespace
    # Pinecone delete by metadata filter
    self._index.delete(filter={"document_id": document_id}, namespace=ns)
    return 0


class VectorStoreFacade:
  """Unified interface selecting Pinecone or in-memory fallback."""

  def __init__(self, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    self._settings = settings
    self._namespace = settings.pinecone_namespace
    try:
      if settings.pinecone_api_key:
        self._store: InMemoryVectorStore | PineconeVectorStore = PineconeVectorStore(settings)
        self._backend = "pinecone"
      else:
        raise ValueError("No Pinecone API key")
    except Exception as exc:
      logger.warning("pinecone_unavailable", reason=str(exc), fallback="in_memory")
      cache_path = settings.upload_dir.parent / "cache" / "vectors.pkl"
      self._store = InMemoryVectorStore(cache_path=cache_path)
      self._backend = "in_memory"

  @property
  def backend(self) -> str:
    return self._backend

  def vector_count(self) -> int:
    if isinstance(self._store, InMemoryVectorStore):
      return self._store.count()
    return -1

  def upsert_chunks(
    self,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
  ) -> int:
    vectors = []
    for chunk, embedding in zip(chunks, embeddings, strict=True):
      vec_id = chunk.get("chunk_id") or str(uuid4())
      meta = {
        "document_id": chunk["document_id"],
        "chunk_id": vec_id,
        "content": chunk["content"],
        "filename": chunk.get("filename", ""),
        "format": chunk.get("format", ""),
      }
      vectors.append((vec_id, embedding, meta))
    return self._store.upsert(vectors, namespace=self._namespace)

  def semantic_search(
    self,
    query_vector: list[float],
    top_k: int,
    document_ids: list[str] | None = None,
  ) -> list[VectorMatch]:
    filter_dict = None
    if document_ids:
      filter_dict = {"document_id": {"$in": document_ids}}
    return self._store.query(
      vector=query_vector,
      top_k=top_k,
      namespace=self._namespace,
      filter_dict=filter_dict,
    )

  def delete_document(self, document_id: str) -> None:
    self._store.delete_by_document(document_id, namespace=self._namespace)
