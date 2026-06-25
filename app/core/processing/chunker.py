"""Document chunking strategies."""

from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings


@dataclass
class DocumentChunk:
  chunk_id: str
  document_id: str
  content: str
  metadata: dict[str, Any] = field(default_factory=dict)


class Chunker:
  def __init__(self) -> None:
    settings = get_settings()
    self._splitter = RecursiveCharacterTextSplitter(
      chunk_size=settings.chunk_size,
      chunk_overlap=settings.chunk_overlap,
      length_function=len,
      separators=["\n\n", "\n", ". ", " ", ""],
    )

  def chunk(
    self,
    text: str,
    document_id: str,
    extra_metadata: dict[str, Any] | None = None,
  ) -> list[DocumentChunk]:
    if not text.strip():
      return []

    base_meta = extra_metadata or {}
    raw_chunks = self._splitter.split_text(text)
    chunks: list[DocumentChunk] = []

    for idx, content in enumerate(raw_chunks):
      chunk_id = f"{document_id}_chunk_{idx}"
      metadata = {
        **base_meta,
        "chunk_index": idx,
        "total_chunks": len(raw_chunks),
      }
      chunks.append(
        DocumentChunk(
          chunk_id=chunk_id,
          document_id=document_id,
          content=content,
          metadata=metadata,
        )
      )
    return chunks
