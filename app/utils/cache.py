"""Redis-backed response cache with in-memory fallback."""

import hashlib
import json
import time
from typing import Any

import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)


class CacheBackend:
  def get(self, key: str) -> str | None:
    raise NotImplementedError

  def set(self, key: str, value: str, ttl: int) -> None:
    raise NotImplementedError

  def delete(self, key: str) -> None:
    raise NotImplementedError


class InMemoryCache(CacheBackend):
  def __init__(self) -> None:
    self._store: dict[str, tuple[str, float]] = {}

  def get(self, key: str) -> str | None:
    entry = self._store.get(key)
    if entry is None:
      return None
    value, expires_at = entry
    if time.time() > expires_at:
      del self._store[key]
      return None
    return value

  def set(self, key: str, value: str, ttl: int) -> None:
    self._store[key] = (value, time.time() + ttl)

  def delete(self, key: str) -> None:
    self._store.pop(key, None)


class RedisCache(CacheBackend):
  def __init__(self, url: str) -> None:
    import redis

    self._client = redis.from_url(url, decode_responses=True)

  def get(self, key: str) -> str | None:
    return self._client.get(key)

  def set(self, key: str, value: str, ttl: int) -> None:
    self._client.setex(key, ttl, value)

  def delete(self, key: str) -> None:
    self._client.delete(key)


class ResponseCache:
  def __init__(self) -> None:
    settings = get_settings()
    self._enabled = settings.cache_enabled
    self._ttl = settings.cache_ttl_seconds
    self._hits = 0
    self._misses = 0

    if settings.cache_enabled:
      try:
        import redis

        redis.from_url(settings.redis_url).ping()
        self._backend: CacheBackend = RedisCache(settings.redis_url)
        logger.info("redis_cache_connected")
      except Exception as exc:
        logger.warning("redis_unavailable", reason=str(exc), fallback="in_memory")
        self._backend = InMemoryCache()
    else:
      self._backend = InMemoryCache()

  @property
  def hit_rate(self) -> float:
    total = self._hits + self._misses
    return self._hits / total if total > 0 else 0.0

  def _make_key(self, prefix: str, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"rag:{prefix}:{digest}"

  def get_chat_response(self, query: str, document_ids: list[str] | None, top_k: int) -> dict | None:
    if not self._enabled:
      return None
    key = self._make_key("chat", {"q": query, "docs": document_ids, "k": top_k})
    raw = self._backend.get(key)
    if raw:
      self._hits += 1
      return json.loads(raw)
    self._misses += 1
    return None

  def set_chat_response(
    self,
    query: str,
    document_ids: list[str] | None,
    top_k: int,
    response: dict[str, Any],
  ) -> None:
    if not self._enabled:
      return
    key = self._make_key("chat", {"q": query, "docs": document_ids, "k": top_k})
    self._backend.set(key, json.dumps(response, default=str), self._ttl)

  def invalidate_document(self, document_id: str) -> None:
    logger.info("cache_invalidate_document", document_id=document_id)
