import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceOut(BaseModel):
    """A document excerpt the answer was grounded on. `index` matches the [n] citations."""

    index: int
    document_id: int
    filename: str
    page_number: int | None = None
    chunk_index: int
    content: str
    similarity: float | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: uuid.UUID | None = Field(
        default=None, description="Continue an existing conversation. Omit to start a new one."
    )
    document_ids: list[int] | None = Field(
        default=None,
        max_length=100,
        description="Restrict retrieval to these documents. Omit to search all ready documents "
        "(or the scope saved on the session).",
    )
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    message_id: int
    answer: str
    search_query: str
    sources: list[SourceOut]


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    sources: list[SourceOut] | None = None
    created_at: datetime


class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    document_ids: list[int] | None = None
    created_at: datetime
    updated_at: datetime


class ChatSessionDetail(ChatSessionOut):
    messages: list[ChatMessageOut]
