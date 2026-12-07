"""Factories for the Gemini chat model and embedding model (created once, reused)."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core.config import settings
from app.core.exceptions import LLMNotConfiguredError


def _require_api_key() -> str:
    if not settings.google_api_key:
        raise LLMNotConfiguredError()
    return settings.google_api_key


@lru_cache
def get_chat_model() -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=_require_api_key(),
        temperature=settings.llm_temperature,
        max_retries=3,
    )


@lru_cache
def get_embedding_model() -> Embeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=_require_api_key(),
        output_dimensionality=settings.embedding_dimension,
    )
