"""Embedding helpers with task-specific Gemini embeddings and dimension validation."""

import logging

from app.core.config import settings
from app.core.exceptions import AppError, LLMProviderError
from app.services.llm_service import get_embedding_model

logger = logging.getLogger(__name__)


def _validate(vectors: list[list[float]]) -> list[list[float]]:
    for vector in vectors:
        if len(vector) != settings.embedding_dimension:
            raise LLMProviderError(
                f"Embedding model returned {len(vector)} dimensions, "
                f"expected {settings.embedding_dimension} (EMBEDDING_DIMENSION)."
            )
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed document chunks (RETRIEVAL_DOCUMENT task type)."""
    if not texts:
        return []
    model = get_embedding_model()
    try:
        vectors = model.embed_documents(
            texts,
            batch_size=settings.embedding_batch_size,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=settings.embedding_dimension,
        )
    except AppError:
        raise
    except Exception as error:
        logger.exception("Document embedding request failed")
        raise LLMProviderError("Failed to generate embeddings for the document.") from error
    return _validate(vectors)


def embed_query(text: str) -> list[float]:
    """Embed a search query (RETRIEVAL_QUERY task type)."""
    model = get_embedding_model()
    try:
        vector = model.embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=settings.embedding_dimension,
        )
    except AppError:
        raise
    except Exception as error:
        logger.exception("Query embedding request failed")
        raise LLMProviderError("Failed to generate an embedding for the query.") from error
    return _validate([vector])[0]
