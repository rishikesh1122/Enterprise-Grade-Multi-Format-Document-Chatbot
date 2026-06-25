"""Document upload and management endpoints."""

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from app.api.deps import ingestion_service
from app.models.schemas import (
  DocumentFormat,
  DocumentInfo,
  DocumentListResponse,
  DocumentStatus,
  DocumentUploadResponse,
  IngestionJobStatus,
)
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])


def _to_info(record) -> DocumentInfo:
  return DocumentInfo(
    document_id=record.document_id,
    filename=record.filename,
    format=DocumentFormat(record.format.value),
    status=DocumentStatus(record.status.value),
    chunk_count=record.chunk_count,
    created_at=record.created_at,
    error=record.error,
  )


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
  background_tasks: BackgroundTasks,
  file: UploadFile = File(...),
  service: IngestionService = Depends(ingestion_service),
) -> DocumentUploadResponse:
  if not file.filename:
    raise HTTPException(status_code=400, detail="Filename is required")

  try:
    record = await service.save_upload(file)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc

  background_tasks.add_task(service.process_document, record.document_id)

  return DocumentUploadResponse(
    document_id=record.document_id,
    filename=record.filename,
    format=DocumentFormat(record.format.value),
    status=DocumentStatus.PENDING,
    message="Document uploaded. Processing started in background.",
  )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
  service: IngestionService = Depends(ingestion_service),
) -> DocumentListResponse:
  docs = [_to_info(d) for d in service.list_documents()]
  return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{document_id}", response_model=DocumentInfo)
async def get_document(
  document_id: str,
  service: IngestionService = Depends(ingestion_service),
) -> DocumentInfo:
  record = service.get_document(document_id)
  if not record:
    raise HTTPException(status_code=404, detail="Document not found")
  return _to_info(record)


@router.get("/{document_id}/status", response_model=IngestionJobStatus)
async def get_document_status(
  document_id: str,
  service: IngestionService = Depends(ingestion_service),
) -> IngestionJobStatus:
  record = service.get_document(document_id)
  if not record:
    raise HTTPException(status_code=404, detail="Document not found")

  progress = 0.0
  if record.status == DocumentStatus.COMPLETED:
    progress = 1.0
  elif record.status == DocumentStatus.PROCESSING:
    progress = 0.5
  elif record.status == DocumentStatus.FAILED:
    progress = 0.0

  message = record.error or f"Status: {record.status.value}"
  return IngestionJobStatus(
    document_id=document_id,
    status=DocumentStatus(record.status.value),
    progress=progress,
    message=message,
  )


@router.delete("/{document_id}")
async def delete_document(
  document_id: str,
  service: IngestionService = Depends(ingestion_service),
) -> dict[str, str]:
  if not service.delete_document(document_id):
    raise HTTPException(status_code=404, detail="Document not found")
  return {"message": "Document deleted", "document_id": document_id}
