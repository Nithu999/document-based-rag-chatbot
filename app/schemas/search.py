from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    document_ids: list[int] | None = Field(default=None, max_length=100)


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    page_number: int | None = None
    chunk_index: int
    content: str
    similarity: float | None = None
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
