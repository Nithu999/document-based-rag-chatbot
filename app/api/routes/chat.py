import json
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.database import SessionLocal, get_db
from app.core.exceptions import AppError
from app.schemas.chat import ChatRequest, ChatResponse, ChatSessionDetail, ChatSessionOut
from app.services import chat_service, document_service
from app.services.rag_service import RAGResult, get_rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


def _prepare(db: Session, request: ChatRequest):
    """Resolve the session, its document scope and recent history."""
    document_service.ensure_documents_exist(db, request.document_ids)
    pipeline = get_rag_pipeline()  # raises 503 early if GOOGLE_API_KEY is missing
    session = chat_service.get_or_create_session(
        db, request.session_id, request.question, request.document_ids
    )
    history = chat_service.load_history(db, session.id)
    return pipeline, session, history


@router.post("", response_model=ChatResponse, summary="Ask a question about your documents")
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    pipeline, session, history = _prepare(db, request)
    result = pipeline.invoke(
        request.question,
        chat_history=history,
        document_ids=session.document_ids,
        top_k=request.top_k,
    )
    sources = chat_service.serialize_sources(result.sources)
    message = chat_service.save_exchange(db, session.id, request.question, result.answer, sources)
    return ChatResponse(
        session_id=session.id,
        message_id=message.id,
        answer=result.answer,
        search_query=result.search_query,
        sources=sources,
    )


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.post(
    "/stream",
    summary="Ask a question and stream the answer (Server-Sent Events)",
    response_description=(
        "SSE stream of events: `session` → `sources` → `token`* → `done` (or `error`)."
    ),
)
def chat_stream(request: ChatRequest, db: Session = Depends(get_db)):
    pipeline, session, history = _prepare(db, request)
    session_id = session.id
    document_ids = session.document_ids
    db.commit()  # persist a new session before streaming starts

    def event_stream() -> Iterator[str]:
        yield _sse("session", {"session_id": str(session_id)})
        result: RAGResult | None = None
        try:
            for event in pipeline.stream(
                request.question,
                chat_history=history,
                document_ids=document_ids,
                top_k=request.top_k,
            ):
                if event["type"] == "token":
                    yield _sse("token", {"content": event["content"]})
                elif event["type"] == "sources":
                    yield _sse("sources", chat_service.serialize_sources(event["sources"]))
                elif event["type"] == "result":
                    result = event["result"]

            if result is None:
                raise RuntimeError("RAG pipeline finished without a result.")
            with SessionLocal() as stream_db:
                message = chat_service.save_exchange(
                    stream_db,
                    session_id,
                    request.question,
                    result.answer,
                    chat_service.serialize_sources(result.sources),
                )
            yield _sse(
                "done",
                {
                    "session_id": str(session_id),
                    "message_id": message.id,
                    "answer": result.answer,
                    "search_query": result.search_query,
                },
            )
        except AppError as error:
            yield _sse("error", {"detail": error.detail, "status_code": error.status_code})
        except Exception:
            logger.exception("Streaming chat failed")
            yield _sse("error", {"detail": "Internal server error.", "status_code": 500})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/sessions", response_model=list[ChatSessionOut], summary="List chat sessions")
def list_sessions(
    response: Response,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    sessions, total = chat_service.list_sessions(db, skip=skip, limit=limit)
    response.headers["X-Total-Count"] = str(total)
    return sessions


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetail,
    summary="Get a chat session with its messages",
)
def get_session(session_id: uuid.UUID, db: Session = Depends(get_db)):
    return chat_service.get_session(db, session_id, with_messages=True)


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session",
)
def delete_session(session_id: uuid.UUID, db: Session = Depends(get_db)):
    chat_service.delete_session(db, session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
