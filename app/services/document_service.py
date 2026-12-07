"""PDF extraction, chunking, document CRUD and the ingestion (embedding) pipeline."""

import hashlib
import logging
import re
from bisect import bisect_right
from dataclasses import dataclass
from io import BytesIO

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal
from app.core.exceptions import AppError, BadRequestError, ConflictError, NotFoundError
from app.models.document import PAGE_SEPARATOR, Document, DocumentChunk, DocumentStatus
from app.services.embedding_service import embed_documents

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
NO_TEXT_MESSAGE = "No selectable text was found in this PDF. It may be scanned and require OCR."

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # keeps \t and \n
_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    page_number: int | None
    content: str


# --------------------------------------------------------------------------- extraction


def clean_text(text: str) -> str:
    """Normalise PDF text. Also strips NUL bytes, which PostgreSQL TEXT rejects."""
    text = _CONTROL_CHARS.sub(" ", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return _BLANK_LINES.sub("\n\n", text).strip()


def extract_pdf_pages(file_data: bytes) -> list[str]:
    """Return the cleaned text of every page (empty string for pages without text)."""
    if PDF_MAGIC not in file_data[:1024]:  # the spec allows leading bytes before the header
        raise BadRequestError("The uploaded file is not a valid PDF.")
    try:
        reader = PdfReader(BytesIO(file_data), strict=False)
        if reader.is_encrypted:
            # Many "encrypted" PDFs only have an owner password and open with an empty one.
            try:
                if not reader.decrypt(""):
                    raise BadRequestError("Password-protected PDFs are not supported.")
            except BadRequestError:
                raise
            except Exception as error:
                raise BadRequestError("Password-protected PDFs are not supported.") from error
        return [clean_text(page.extract_text() or "") for page in reader.pages]
    except BadRequestError:
        raise
    except Exception as error:
        raise BadRequestError("Unable to read this PDF file.") from error


def join_pages(pages: list[str]) -> str:
    return PAGE_SEPARATOR.join(pages)


def split_pages(extracted_text: str) -> list[str]:
    return extracted_text.split(PAGE_SEPARATOR) if extracted_text else []


# --------------------------------------------------------------------------- chunking


def chunk_pages(
    pages: list[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkData]:
    """Split the whole document into overlapping chunks, tagging each with its start page.

    The document is split as one text (so chunks can span page breaks), and each chunk's
    start offset is mapped back to the page it begins on.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = min(
        chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        chunk_size // 2,
    )

    joiner = "\n\n"
    page_starts: list[int] = []
    parts: list[str] = []
    offset = 0
    for page in pages:
        page_starts.append(offset)
        parts.append(page)
        offset += len(page) + len(joiner)
    full_text = joiner.join(parts)
    if not full_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )
    chunks: list[ChunkData] = []
    for doc in splitter.create_documents([full_text]):
        content = doc.page_content.strip()
        if not content:
            continue
        start = doc.metadata.get("start_index", -1)
        page_number = bisect_right(page_starts, start) if start >= 0 else None
        chunks.append(ChunkData(len(chunks), page_number, content))
    return chunks


# --------------------------------------------------------------------------- CRUD


def get_document(db: Session, document_id: int) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return document


def list_documents(
    db: Session, skip: int = 0, limit: int = 50, status: str | None = None
) -> tuple[list[Document], int]:
    query = select(Document)
    count_query = select(func.count(Document.id))
    if status:
        query = query.where(Document.status == status)
        count_query = count_query.where(Document.status == status)
    documents = db.scalars(
        query.order_by(Document.created_at.desc(), Document.id.desc()).offset(skip).limit(limit)
    ).all()
    return list(documents), db.scalar(count_query) or 0


def ensure_documents_exist(db: Session, document_ids: list[int] | None) -> None:
    if not document_ids:
        return
    found = set(db.scalars(select(Document.id).where(Document.id.in_(document_ids))).all())
    missing = sorted(set(document_ids) - found)
    if missing:
        raise NotFoundError(f"Document(s) not found: {', '.join(map(str, missing))}.")


def create_document(db: Session, filename: str, content_type: str, file_data: bytes) -> Document:
    """Validate and store a PDF. Chunking/embedding happens later in `ingest_document`."""
    file_hash = hashlib.sha256(file_data).hexdigest()
    existing = db.scalar(select(Document).where(Document.file_hash == file_hash))
    if existing is not None:
        raise ConflictError(
            f"This file was already uploaded as document {existing.id} ('{existing.filename}')."
        )

    pages = extract_pdf_pages(file_data)
    has_text = any(page.strip() for page in pages)
    extracted_text = join_pages(pages)

    document = Document(
        filename=filename[:255],
        content_type=content_type or "application/pdf",
        file_size=len(file_data),
        file_hash=file_hash,
        file_data=file_data,
        extracted_text=extracted_text,
        text_length=len(extracted_text) - extracted_text.count(PAGE_SEPARATOR),
        page_count=len(pages),
        status=DocumentStatus.PENDING if has_text else DocumentStatus.FAILED,
        error_message=None if has_text else NO_TEXT_MESSAGE,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def mark_for_reindex(db: Session, document_id: int, force: bool = False) -> Document:
    document = get_document(db, document_id)
    if document.status == DocumentStatus.PROCESSING and not force:
        raise ConflictError(
            "This document is already being processed. Use force=true only if processing "
            "was interrupted (e.g. by a server restart)."
        )
    if not document.text_length:
        raise BadRequestError(NO_TEXT_MESSAGE)
    document.status = DocumentStatus.PENDING
    document.error_message = None
    db.commit()
    db.refresh(document)
    return document


def delete_document(db: Session, document_id: int) -> None:
    document = get_document(db, document_id)
    db.delete(document)  # chunks are removed by ON DELETE CASCADE
    db.commit()


# --------------------------------------------------------------------------- ingestion


def ingest_document(document_id: int) -> None:
    """Chunk, embed and store a document's text in pgvector.

    Runs as a FastAPI background task with its own database session. Never raises: any
    failure is recorded on the document (`status=failed`, `error_message`).
    """
    with SessionLocal() as db:
        document = db.get(Document, document_id)
        if document is None:
            logger.warning("Ingestion skipped: document %s no longer exists", document_id)
            return

        document.status = DocumentStatus.PROCESSING
        document.error_message = None
        db.commit()

        try:
            chunks = chunk_pages(split_pages(document.extracted_text))
            if not chunks:
                raise BadRequestError(NO_TEXT_MESSAGE)

            vectors = embed_documents([chunk.content for chunk in chunks])

            db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
            db.execute(
                insert(DocumentChunk),
                [
                    {
                        "document_id": document_id,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "content": chunk.content,
                        "embedding": vector,
                    }
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
            document.chunk_count = len(chunks)
            document.status = DocumentStatus.READY
            db.commit()
            logger.info("Document %s ingested: %s chunks", document_id, len(chunks))

        except Exception as error:
            db.rollback()
            if isinstance(error, AppError):
                message = error.detail
                logger.warning("Ingestion of document %s failed: %s", document_id, message)
            else:
                message = "Unexpected error while processing the document."
                logger.exception("Ingestion of document %s failed", document_id)
            document = db.get(Document, document_id)
            if document is not None:
                document.status = DocumentStatus.FAILED
                document.error_message = message
                document.chunk_count = 0
                db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
                db.commit()
