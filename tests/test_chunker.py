"""Unit tests for text chunking."""

from app.core.processing.chunker import Chunker


def test_chunker_splits_text():
  chunker = Chunker()
  text = "Word " * 200
  chunks = chunker.chunk(text, document_id="doc-1")

  assert len(chunks) > 1
  assert all(c.document_id == "doc-1" for c in chunks)
  assert chunks[0].chunk_id == "doc-1_chunk_0"


def test_chunker_empty_text():
  chunker = Chunker()
  chunks = chunker.chunk("   ", document_id="doc-2")
  assert chunks == []
