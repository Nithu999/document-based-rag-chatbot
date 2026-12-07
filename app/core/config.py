from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / `.env`."""

    # --- Application ---
    app_name: str = "Document Chatbot API"
    app_version: str = "2.0.0"
    log_level: str = "INFO"
    # Comma-separated list of allowed origins, e.g. "http://localhost:3000,https://app.example.com"
    cors_origins: str = "*"

    # --- PostgreSQL + pgvector ---
    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/document_chatbot"
    )
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_echo: bool = False

    # --- Google Gemini ---
    google_api_key: str | None = None
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    embedding_model: str = "gemini-embedding-001"
    # Must match the vector column size. Changing it requires recreating `document_chunks`.
    embedding_dimension: int = Field(default=768, gt=0, le=2000)
    embedding_batch_size: int = Field(default=50, gt=0, le=100)

    # --- Ingestion ---
    max_upload_size_mb: int = Field(default=15, gt=0)
    chunk_size: int = Field(default=1000, gt=100)
    chunk_overlap: int = Field(default=200, ge=0)

    # --- Retrieval / RAG ---
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    # Chunks with cosine similarity below this are ignored (0 disables the filter).
    retrieval_min_similarity: float = Field(default=0.35, ge=0.0, le=1.0)
    # Combine pgvector similarity search with PostgreSQL full-text search (RRF fusion).
    hybrid_search: bool = True
    # Number of previous user/assistant turns sent to the LLM.
    chat_history_turns: int = Field(default=6, ge=0, le=50)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("database_url")
    @classmethod
    def use_psycopg_driver(cls, value: str) -> str:
        """Accept plain `postgres://` / `postgresql://` URLs and force the psycopg 3 driver."""
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        return value

    @field_validator("google_api_key")
    @classmethod
    def empty_key_is_none(cls, value: str | None) -> str | None:
        return value.strip() or None if value else None

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def llm_configured(self) -> bool:
        return bool(self.google_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
