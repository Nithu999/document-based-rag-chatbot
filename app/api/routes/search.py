from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.search import SearchRequest, SearchResponse
from app.services import document_service, vector_store
from app.services.embedding_service import embed_query

router = APIRouter(prefix="/search", tags=["Search"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Semantic + keyword search over document chunks (no LLM answer)",
)
def search(request: SearchRequest, db: Session = Depends(get_db)):
    document_service.ensure_documents_exist(db, request.document_ids)
    query_embedding = embed_query(request.query)
    results = vector_store.search(
        db,
        request.query,
        query_embedding,
        top_k=request.top_k,
        document_ids=request.document_ids,
    )
    return {"query": request.query, "results": [chunk.to_dict() for chunk in results]}
