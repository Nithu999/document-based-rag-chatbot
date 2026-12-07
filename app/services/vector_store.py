"""Retrieval over pgvector: cosine similarity search, full-text search and hybrid fusion."""

import re
from dataclasses import asdict, dataclass

from sqlalchemy import Select, func, select, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import TEXT_SEARCH_CONFIG, Document, DocumentChunk, DocumentStatus

# Reciprocal Rank Fusion constant (standard value from the RRF paper).
RRF_K = 60
# How many candidates each retriever contributes before fusion, relative to top_k.
CANDIDATE_MULTIPLIER = 4
# HNSW search breadth; higher = better recall when filtering by document.
HNSW_EF_SEARCH = 100

_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    page_number: int | None
    chunk_index: int
    content: str
    similarity: float | None
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _base_query(query_embedding: list[float], document_ids: list[int] | None) -> Select:
    similarity = (1 - DocumentChunk.embedding.cosine_distance(query_embedding)).label("similarity")
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            similarity,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.READY)
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    return stmt


def _row_to_chunk(row, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row.id,
        document_id=row.document_id,
        filename=row.filename,
        page_number=row.page_number,
        chunk_index=row.chunk_index,
        content=row.content,
        similarity=round(float(row.similarity), 4) if row.similarity is not None else None,
        score=score,
    )


def _keyword_tsquery(query: str) -> str | None:
    """Build an OR-ed tsquery from the query's words (safe against tsquery syntax)."""
    words = sorted({word.lower() for word in _WORDS.findall(query) if len(word) > 1})
    return " | ".join(words[:64]) or None


def vector_search(
    db: Session,
    query_embedding: list[float],
    limit: int,
    document_ids: list[int] | None = None,
    min_similarity: float = 0.0,
):
    db.execute(text(f"SET LOCAL hnsw.ef_search = {max(HNSW_EF_SEARCH, limit)}"))
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    stmt = _base_query(query_embedding, document_ids).order_by(distance).limit(limit)
    rows = db.execute(stmt).all()
    return [row for row in rows if row.similarity is not None and row.similarity >= min_similarity]


def keyword_search(
    db: Session,
    query: str,
    query_embedding: list[float],
    limit: int,
    document_ids: list[int] | None = None,
    min_similarity: float = 0.0,
):
    tsquery_text = _keyword_tsquery(query)
    if not tsquery_text:
        return []
    tsquery = func.to_tsquery(TEXT_SEARCH_CONFIG, tsquery_text)
    rank = func.ts_rank_cd(DocumentChunk.content_tsv, tsquery)
    stmt = (
        _base_query(query_embedding, document_ids)
        .where(DocumentChunk.content_tsv.op("@@")(tsquery))
        .order_by(rank.desc())
        .limit(limit)
    )
    rows = db.execute(stmt).all()
    return [row for row in rows if row.similarity is not None and row.similarity >= min_similarity]


def search(
    db: Session,
    query: str,
    query_embedding: list[float],
    top_k: int | None = None,
    document_ids: list[int] | None = None,
    min_similarity: float | None = None,
    hybrid: bool | None = None,
) -> list[RetrievedChunk]:
    """Return the `top_k` most relevant chunks for a query.

    With hybrid search enabled, semantic (pgvector) and keyword (full-text) results are
    merged with Reciprocal Rank Fusion. Both are filtered by the cosine-similarity floor so
    keyword matches cannot pull in unrelated passages.
    """
    top_k = top_k or settings.retrieval_top_k
    min_similarity = (
        settings.retrieval_min_similarity if min_similarity is None else min_similarity
    )
    hybrid = settings.hybrid_search if hybrid is None else hybrid
    candidates = top_k * CANDIDATE_MULTIPLIER if hybrid else top_k

    ranked_lists = [vector_search(db, query_embedding, candidates, document_ids, min_similarity)]
    if hybrid:
        ranked_lists.append(
            keyword_search(db, query, query_embedding, candidates, document_ids, min_similarity)
        )

    scores: dict[int, float] = {}
    rows_by_id = {}
    for rows in ranked_lists:
        for rank, row in enumerate(rows, start=1):
            scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (RRF_K + rank)
            rows_by_id[row.id] = row

    best = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:top_k]
    return [_row_to_chunk(rows_by_id[chunk_id], round(scores[chunk_id], 6)) for chunk_id in best]
