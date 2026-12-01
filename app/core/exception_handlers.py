import http
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import AppException
from app.core.logging import get_request_id
from app.schemas.common import APIError, APIErrorResponse

logger = logging.getLogger("app.exceptions")


def _get_request_metadata(request: Request) -> tuple[str, str, str | None]:
    """Safely extracts method, path, and request_id even if request is a mock/SimpleNamespace."""
    method = getattr(request, "method", "UNKNOWN")
    url = getattr(request, "url", None)
    path = getattr(url, "path", str(url)) if url else "-"
    req_id = get_request_id()
    if not req_id:
        state = getattr(request, "state", None)
        req_id = getattr(state, "request_id", None) if state else None
    return method, path, req_id


async def app_exception_handler(
    request: Request,
    exc: AppException,
) -> JSONResponse:
    method, path, request_id = _get_request_metadata(request)
    if exc.status_code >= 500:
        logger.error(
            "AppException [%s] on %s %s [req:%s]: %s (details=%s)",
            exc.code,
            method,
            path,
            request_id,
            exc.message,
            exc.details,
        )
    else:
        logger.warning(
            "AppException [%s] on %s %s [req:%s]: %s (details=%s)",
            exc.code,
            method,
            path,
            request_id,
            exc.message,
            exc.details,
        )

    payload = APIErrorResponse(
        success=False,
        message=exc.message,
        error=APIError(
            code=exc.code,
            details=exc.details,
            request_id=request_id,
        ),
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
        headers=headers,
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    try:
        phrase = http.HTTPStatus(exc.status_code).name
    except ValueError:
        phrase = f"HTTP_{exc.status_code}"

    message = exc.detail if isinstance(exc.detail, str) else "Request error occurred."
    details = exc.detail if not isinstance(exc.detail, str) else None
    method, path, request_id = _get_request_metadata(request)

    if exc.status_code >= 500:
        logger.error(
            "HTTPException [%s] on %s %s [req:%s]: %s",
            phrase,
            method,
            path,
            request_id,
            message,
        )
    else:
        logger.info(
            "HTTPException [%s] on %s %s [req:%s]: %s",
            phrase,
            method,
            path,
            request_id,
            message,
        )

    payload = APIErrorResponse(
        success=False,
        message=message,
        error=APIError(
            code=phrase,
            details=details,
            request_id=request_id,
        ),
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
        headers=headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors = []

    for error in exc.errors():
        location = error.get("loc", [])

        field = ".".join(
            str(item)
            for item in location
            if item not in ("body", "query", "path")
        )

        errors.append(
            {
                "field": field or None,
                "message": error.get("msg"),
                "type": error.get("type"),
            }
        )

    method, path, request_id = _get_request_metadata(request)
    logger.warning(
        "RequestValidationError on %s %s [req:%s]: %s",
        method,
        path,
        request_id,
        errors,
    )

    payload = APIErrorResponse(
        success=False,
        message="Validation failed.",
        error=APIError(
            code="VALIDATION_ERROR",
            details=errors,
            request_id=request_id,
        ),
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(
        status_code=422,
        content=payload.model_dump(),
        headers=headers,
    )


async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    method, path, request_id = _get_request_metadata(request)
    logger.exception(
        "Unhandled server crash on %s %s [req:%s]: %s",
        method,
        path,
        request_id,
        exc,
    )

    payload = APIErrorResponse(
        success=False,
        message="An unexpected error occurred.",
        error=APIError(
            code="INTERNAL_SERVER_ERROR",
            details=None,
            request_id=request_id,
        ),
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(
        status_code=500,
        content=payload.model_dump(),
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
