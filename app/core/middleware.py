import logging
import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.logging import request_id_ctx

logger = logging.getLogger("app.access")

CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://your-production-frontend.com",
]


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to trace requests with a correlation ID, measure latency,

    and emit structured HTTP access logs.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Extract or generate correlation ID
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        token = request_id_ctx.set(request_id)
        request.state.request_id = request_id

        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000.0

            # Attach tracing headers to response
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time"] = f"{duration_ms:.2f}ms"

            status_code = response.status_code
            client_ip = request.client.host if request.client else "-"
            method = request.method
            url = request.url.path

            if status_code >= 500:
                logger.error(
                    "HTTP %s %s - %d Internal Server Error (%.2fms) [client=%s]",
                    method,
                    url,
                    status_code,
                    duration_ms,
                    client_ip,
                )
            elif status_code >= 400:
                logger.warning(
                    "HTTP %s %s - %d Client Error (%.2fms) [client=%s]",
                    method,
                    url,
                    status_code,
                    duration_ms,
                    client_ip,
                )
            else:
                logger.info(
                    "HTTP %s %s - %d OK (%.2fms) [client=%s]",
                    method,
                    url,
                    status_code,
                    duration_ms,
                    client_ip,
                )

            return response
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            client_ip = request.client.host if request.client else "-"
            logger.error(
                "HTTP %s %s - 500 Exception (%.2fms) [client=%s]: %s",
                request.method,
                request.url.path,
                duration_ms,
                client_ip,
                exc,
            )
            raise
        finally:
            request_id_ctx.reset(token)


def setup_middleware(app: FastAPI) -> None:
    """Register all application middlewares."""
    # Request logging should be outermost to capture accurate duration and request_id
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def setup_cors(app: FastAPI) -> None:
    """Backward compatibility helper for setup_cors."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
