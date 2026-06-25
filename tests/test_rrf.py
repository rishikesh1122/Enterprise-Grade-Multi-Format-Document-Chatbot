"""Unit tests for RRF retrieval fusion."""

from app.core.retrieval.rrf import reciprocal_rank_fusion
from app.core.vectorstore.pinecone_store import VectorMatch


def test_rrf_merges_two_lists():
  list_a = [
    VectorMatch(id="a", score=0.9, metadata={}, content="doc a"),
    VectorMatch(id="b", score=0.8, metadata={}, content="doc b"),
  ]
  list_b = [
    VectorMatch(id="b", score=0.85, metadata={}, content="doc b"),
    VectorMatch(id="c", score=0.7, metadata={}, content="doc c"),
  ]

  results = reciprocal_rank_fusion([list_a, list_b], k=60)

  assert len(results) == 3
  ids = [r.id for r in results]
  assert "b" in ids
  assert results[0].id == "b"


def test_rrf_single_list():
  matches = [
    VectorMatch(id="x", score=0.5, metadata={}, content="test"),
  ]
  results = reciprocal_rank_fusion([matches])
  assert len(results) == 1
  assert results[0].id == "x"
