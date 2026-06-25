"""Document ingestion pipeline service."""

import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import structlog
from fastapi import UploadFile

from app.config import get_settings
from app.core.embeddings.embedder import get_embedder
from app.core.parsers import get_parser
from app.core.processing.chunker import Chunker
from app.core.processing.cleaner import TextCleaner
from app.core.vectorstore.pinecone_store import VectorStoreFacade
from app.models.schemas import DocumentFormat, DocumentStatus
from app.services.metrics_service import get_metrics

logger = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}


class DocumentRecord:
  def __init__(
    self,
    document_id: str,
    filename: str,
    fmt: DocumentFormat,
    status: DocumentStatus = DocumentStatus.PENDING,
  ) -> None:
    self.document_id = document_id
    self.filename = filename
    self.format = fmt
    self.status = status
    self.chunk_count = 0
    self.created_at = datetime.now(UTC)
    self.error: str | None = None
    self.file_path: Path | None = None


class IngestionService:
  _instance: "IngestionService | None" = None
  _lock = Lock()

  def __new__(cls) -> "IngestionService":
    with cls._lock:
      if cls._instance is None:
        cls._instance = super().__new__(cls)
        cls._instance._initialized = False
      return cls._instance

  def __init__(self) -> None:
    if self._initialized:
      return
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    self._registry_path = settings.upload_dir / "registry.json"
    self._documents: dict[str, DocumentRecord] = {}
    self._chunker = Chunker()
    self._cleaner = TextCleaner()
    self._embedder = get_embedder(settings)
    self._vector_store = VectorStoreFacade(settings)
    self._load_registry()
    self._reindex_if_needed()
    self._initialized = True

  def _reindex_if_needed(self) -> None:
    if self._vector_store.backend != "in_memory":
      return
    if self._vector_store.vector_count() > 0:
      return
    completed = [
      d for d in self._documents.values()
      if d.status == DocumentStatus.COMPLETED and d.file_path
    ]
    if not completed:
      return
    logger.info("vector_store_empty_reindexing", documents=len(completed))
    for record in completed:
      self.process_document(record.document_id, reindex=True)

  def _load_registry(self) -> None:
    if self._registry_path.exists():
      data = json.loads(self._registry_path.read_text())
      for item in data:
        record = DocumentRecord(
          document_id=item["document_id"],
          filename=item["filename"],
          fmt=DocumentFormat(item["format"]),
          status=DocumentStatus(item["status"]),
        )
        record.chunk_count = item.get("chunk_count", 0)
        record.created_at = datetime.fromisoformat(item["created_at"])
        record.error = item.get("error")
        file_path = get_settings().upload_dir / item["document_id"] / item["filename"]
        record.file_path = file_path if file_path.exists() else None
        self._documents[record.document_id] = record

  def _save_registry(self) -> None:
    data = [
      {
        "document_id": d.document_id,
        "filename": d.filename,
        "format": d.format.value,
        "status": d.status.value,
        "chunk_count": d.chunk_count,
        "created_at": d.created_at.isoformat(),
        "error": d.error,
      }
      for d in self._documents.values()
    ]
    self._registry_path.write_text(json.dumps(data, indent=2))

  async def save_upload(self, file: UploadFile) -> DocumentRecord:
    settings = get_settings()
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
      raise ValueError(f"Unsupported file type: {ext}")

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
      raise ValueError(f"File exceeds {settings.max_upload_size_mb}MB limit")

    document_id = str(uuid.uuid4())
    doc_dir = settings.upload_dir / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    file_path = doc_dir / (file.filename or f"document{ext}")
    file_path.write_bytes(content)

    fmt = DocumentFormat(ext.lstrip("."))
    record = DocumentRecord(document_id, file.filename or file_path.name, fmt)
    record.file_path = file_path
    self._documents[document_id] = record
    self._save_registry()
    logger.info("document_uploaded", document_id=document_id, filename=record.filename)
    return record

  def process_document(self, document_id: str, reindex: bool = False) -> DocumentRecord:
    record = self._documents.get(document_id)
    if not record or not record.file_path:
      raise ValueError(f"Document not found: {document_id}")

    if not reindex:
      record.status = DocumentStatus.PROCESSING
      self._save_registry()

    try:
      parser = get_parser(record.format.value)
      raw_text = parser.parse(record.file_path)
      if not raw_text.strip():
        raise ValueError(
          "No content extracted from document. "
          "If this is a scanned/image PDF, install Tesseract OCR "
          "(https://github.com/UB-Mannheim/tesseract/wiki) and retry."
        )

      chunks = self._chunker.chunk(
        raw_text,
        document_id,
        extra_metadata={
          "filename": record.filename,
          "format": record.format.value,
        },
      )
      if not chunks:
        raise ValueError("No content extracted from document")

      texts = [c.content for c in chunks]
      embeddings = self._embedder.embed_texts(texts)
      chunk_dicts = [
        {
          "chunk_id": c.chunk_id,
          "document_id": c.document_id,
          "content": c.content,
          "filename": record.filename,
          "format": record.format.value,
        }
        for c in chunks
      ]
      self._vector_store.upsert_chunks(chunk_dicts, embeddings)

      record.chunk_count = len(chunks)
      record.status = DocumentStatus.COMPLETED
      if not reindex:
        get_metrics().increment_documents()
      logger.info(
        "document_processed",
        document_id=document_id,
        chunks=len(chunks),
        backend=self._vector_store.backend,
      )
    except Exception as exc:
      record.status = DocumentStatus.FAILED
      record.error = str(exc)
      logger.error("document_processing_failed", document_id=document_id, error=str(exc))

    self._save_registry()
    return record

  def get_document(self, document_id: str) -> DocumentRecord | None:
    return self._documents.get(document_id)

  def list_documents(self) -> list[DocumentRecord]:
    return list(self._documents.values())

  def delete_document(self, document_id: str) -> bool:
    record = self._documents.pop(document_id, None)
    if not record:
      return False
    self._vector_store.delete_document(document_id)
    doc_dir = get_settings().upload_dir / document_id
    if doc_dir.exists():
      shutil.rmtree(doc_dir)
    self._save_registry()
    get_metrics().decrement_documents()
    return True

  @property
  def vector_store(self) -> VectorStoreFacade:
    return self._vector_store


def get_ingestion_service() -> IngestionService:
  return IngestionService()
