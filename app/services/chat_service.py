"""Chat sessions and message persistence."""

import uuid
from typing import Any

from langchain_core.messages import BaseMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.models.chat import ChatMessage, ChatSession, MessageRole
from app.services.rag_service import history_to_messages
from app.services.vector_store import RetrievedChunk

TITLE_MAX_LENGTH = 80
SOURCE_PREVIEW_LENGTH = 500


def get_session(db: Session, session_id: uuid.UUID, with_messages: bool = False) -> ChatSession:
    options = [selectinload(ChatSession.messages)] if with_messages else []
    session = db.get(ChatSession, session_id, options=options)
    if session is None:
        raise NotFoundError(f"Chat session {session_id} not found.")
    return session


def list_sessions(db: Session, skip: int = 0, limit: int = 50) -> tuple[list[ChatSession], int]:
    sessions = db.scalars(
        select(ChatSession).order_by(ChatSession.updated_at.desc()).offset(skip).limit(limit)
    ).all()
    total = db.scalar(select(func.count(ChatSession.id))) or 0
    return list(sessions), total


def get_or_create_session(
    db: Session,
    session_id: uuid.UUID | None,
    question: str,
    document_ids: list[int] | None,
) -> ChatSession:
    """Load the session (updating its document scope if given) or start a new one."""
    if session_id is not None:
        session = get_session(db, session_id)
        if document_ids is not None:
            session.document_ids = document_ids or None
        return session

    title = question if len(question) <= TITLE_MAX_LENGTH else question[: TITLE_MAX_LENGTH - 1] + "…"
    session = ChatSession(title=title, document_ids=document_ids or None)
    db.add(session)
    db.flush()
    return session


def load_history(db: Session, session_id: uuid.UUID, turns: int | None = None) -> list[BaseMessage]:
    """Return the last `turns` user/assistant exchanges as LangChain messages."""
    turns = settings.chat_history_turns if turns is None else turns
    if turns <= 0:
        return []
    rows = db.execute(
        select(ChatMessage.role, ChatMessage.content)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.desc())
        .limit(turns * 2)
    ).all()
    return history_to_messages([(row.role, row.content) for row in reversed(rows)])


def serialize_sources(sources: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "document_id": chunk.document_id,
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content[:SOURCE_PREVIEW_LENGTH],
            "similarity": chunk.similarity,
        }
        for index, chunk in enumerate(sources, start=1)
    ]


def save_exchange(
    db: Session,
    session_id: uuid.UUID,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
) -> ChatMessage:
    """Persist the user question and assistant answer; returns the assistant message."""
    db.add(ChatMessage(session_id=session_id, role=MessageRole.USER, content=question))
    assistant = ChatMessage(
        session_id=session_id, role=MessageRole.ASSISTANT, content=answer, sources=sources
    )
    db.add(assistant)
    session = db.get(ChatSession, session_id)
    if session is not None:
        session.updated_at = func.now()
    db.commit()
    db.refresh(assistant)
    return assistant


def delete_session(db: Session, session_id: uuid.UUID) -> None:
    db.delete(get_session(db, session_id))
    db.commit()
