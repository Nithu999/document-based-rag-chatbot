import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.search import router as search_router
from app.core.config import settings
from app.core.database import check_database, init_db
from app.core.exceptions import register_exception_handlers

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if not settings.llm_configured:
        logger.warning("GOOGLE_API_KEY is not set: uploads are stored but chat/search are disabled.")
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "Retrieval-Augmented Generation over your PDFs — FastAPI, LangGraph, "
        "PostgreSQL + pgvector and Google Gemini."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials="*" not in settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Total-Count"],
)

register_exception_handlers(app)

app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(search_router)


@app.get("/", tags=["Health"])
def home():
    return {"message": f"Welcome to {settings.app_name}", "docs": "/docs"}


@app.get("/health", tags=["Health"], summary="Liveness probe")
def health():
    return {"status": "healthy"}


@app.get("/health/ready", tags=["Health"], summary="Readiness probe (database, pgvector, LLM)")
def readiness():
    try:
        database = check_database()
    except SQLAlchemyError:
        logger.exception("Database readiness check failed")
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "database": {"connected": False}},
        )
    ready = bool(database["pgvector"])
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "unavailable",
            "database": database,
            "llm_configured": settings.llm_configured,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
        },
    )
