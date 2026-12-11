import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from src.security.redaction import redact_text

logger = logging.getLogger("omnigen.errors")


class OmniGenError(Exception):
    """Base class for all expected application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str = "Something went wrong", details=None):
        super().__init__(message)
        self.message = message
        self.details = details


class BadRequestError(OmniGenError):
    status_code = 400
    code = "bad_request"


class UnauthorizedError(OmniGenError):
    status_code = 401
    code = "unauthorized"


class ForbiddenError(OmniGenError):
    status_code = 403
    code = "forbidden"


class NotFoundError(OmniGenError):
    status_code = 404
    code = "not_found"


class ConflictError(OmniGenError):
    status_code = 409
    code = "conflict"


class ServiceUnavailableError(OmniGenError):
    """Use this when an AI module (LLM, vision, etc.) is down."""

    status_code = 503
    code = "service_unavailable"


def _error_body(code: str, message: str, details=None) -> dict:
    return {"error": {"code": code, "message": message, "details": details}}


def _safe_validation_errors(errors) -> list[dict]:
    """Keep only where (loc), what (msg) and which rule (type) failed.

    Pydantic also returns the offending value under "input". That value can be a
    password or a private text, so it is never sent back.
    """
    return [
        {key: item[key] for key in ("loc", "msg", "type") if key in item}
        for item in errors
    ]


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(OmniGenError)
    async def omnigen_error_handler(request: Request, exc: OmniGenError):
        # The message can contain text the caller sent, so secrets are hidden in the log
        logger.warning(
            "%s on %s: %s", exc.code, request.url.path, redact_text(exc.message)
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ):
        logger.warning("validation_error on %s", request.url.path)
        return JSONResponse(
            status_code=422,
            content=_error_body(
                "validation_error",
                "Request validation failed",
                jsonable_encoder(_safe_validation_errors(exc.errors())),
            ),
        )

    @app.exception_handler(OperationalError)
    async def database_unavailable_handler(
        request: Request, exc: OperationalError
    ):
        logger.error(
            "Database unavailable on %s: %s", request.url.path, type(exc).__name__
        )
        return JSONResponse(
            status_code=503,
            content=_error_body(
                "service_unavailable", "Database is unavailable"
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content=_error_body("internal_error", "Internal server error"),
        )