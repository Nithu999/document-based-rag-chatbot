from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Base class for errors that map cleanly to an HTTP response."""

    status_code: int = 500
    default_detail: str = "Internal server error."

    def __init__(self, detail: str | None = None):
        self.detail = detail or self.default_detail
        super().__init__(self.detail)


class NotFoundError(AppError):
    status_code = 404
    default_detail = "Resource not found."


class ConflictError(AppError):
    status_code = 409
    default_detail = "Resource already exists."


class BadRequestError(AppError):
    status_code = 400
    default_detail = "Bad request."


class LLMNotConfiguredError(AppError):
    status_code = 503
    default_detail = "GOOGLE_API_KEY is not configured on the server."


class LLMProviderError(AppError):
    status_code = 502
    default_detail = "The AI provider request failed. Please try again."


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
