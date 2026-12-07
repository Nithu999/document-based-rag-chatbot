from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, Response, UploadFile, status
from sqlalchemy.orm import Session, undefer

from app.core.config import settings
from app.core.database import get_db
from app.models.document import Document, DocumentStatus
from app.schemas.document import DocumentListResponse, DocumentOut
from app.services import document_service

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}


@router.post(
    "/upload",
    response_model=DocumentOut,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF; it is chunked and embedded in the background",
)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only PDF files are supported.")
    if (file.content_type or "") not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only PDF files are supported.")

    try:
        file_data = file.file.read(settings.max_upload_size_bytes + 1)
    finally:
        file.file.close()

    if not file_data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")
    if len(file_data) > settings.max_upload_size_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File size must not exceed {settings.max_upload_size_mb} MB.",
        )

    document = document_service.create_document(
        db, filename=file.filename, content_type="application/pdf", file_data=file_data
    )
    if document.status == DocumentStatus.PENDING:
        background_tasks.add_task(document_service.ingest_document, document.id)
    return document


@router.get("", response_model=DocumentListResponse, summary="List documents")
def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    status_filter: DocumentStatus | None = Query(None, alias="status"),
    db: Session = Depends(get_db),
):
    documents, total = document_service.list_documents(
        db, skip=skip, limit=limit, status=status_filter.value if status_filter else None
    )
    return {"items": documents, "total": total, "skip": skip, "limit": limit}


@router.get("/{document_id}", response_model=DocumentOut, summary="Get a document")
def get_document(document_id: int, db: Session = Depends(get_db)):
    return document_service.get_document(db, document_id)


@router.get("/{document_id}/download", summary="Download the original PDF")
def download_document(document_id: int, db: Session = Depends(get_db)):
    document = db.get(Document, document_id, options=[undefer(Document.file_data)])
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {document_id} not found.")
    return Response(
        content=document.file_data,
        media_type=document.content_type,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(document.filename)}"
        },
    )


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentOut,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-chunk and re-embed a document (e.g. after changing chunk settings)",
)
def reindex_document(
    document_id: int,
    background_tasks: BackgroundTasks,
    force: bool = Query(False, description="Reindex even if the document is stuck in 'processing'."),
    db: Session = Depends(get_db),
):
    document = document_service.mark_for_reindex(db, document_id, force=force)
    background_tasks.add_task(document_service.ingest_document, document.id)
    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its embeddings",
)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document_service.delete_document(db, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
