"""Unit tests for mock embedder."""

from app.core.embeddings.embedder import MockEmbedder


def test_mock_embedder_deterministic():
  embedder = MockEmbedder(dimension=128)
  vec1 = embedder.embed_query("hello world")
  vec2 = embedder.embed_query("hello world")
  vec3 = embedder.embed_query("different text")

  assert len(vec1) == 128
  assert vec1 == vec2
  assert vec1 != vec3


def test_mock_embedder_batch():
  embedder = MockEmbedder(dimension=64)
  texts = ["a", "b", "c"]
  vectors = embedder.embed_texts(texts)
  assert len(vectors) == 3
  assert all(len(v) == 64 for v in vectors)
