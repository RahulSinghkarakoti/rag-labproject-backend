import logging
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from app.core.config import settings
from app.core.exception_handlers import register_exception_handlers
from app.core.logging import (
    ColoredConsoleFormatter,
    ContextualLogFilter,
    get_request_id,
    request_id_ctx,
    set_request_id,
    setup_logging,
)
from app.core.middleware import RequestLoggingMiddleware


def test_contextual_log_filter():
    filter_obj = ContextualLogFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="test message",
        args=(),
        exc_info=None,
    )

    # When context is unset
    set_request_id(None)
    filter_obj.filter(record)
    assert record.request_id == "-"

    # When context is set
    token = request_id_ctx.set("req_test123")
    try:
        filter_obj.filter(record)
        assert record.request_id == "req_test123"
    finally:
        request_id_ctx.reset(token)


def test_colored_console_formatter():
    formatter = ColoredConsoleFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=42,
        msg="Informational message",
        args=(),
        exc_info=None,
    )
    record.request_id = "req_abc456"
    formatted = formatter.format(record)

    # Check that colors and elements are included
    assert "INFO" in formatted
    assert "app.test" in formatted
    assert "req_abc456" in formatted
    assert "Informational message" in formatted
    assert "\x1b[32m" in formatted  # Green color code for INFO


def test_setup_logging_creates_files(tmp_path, monkeypatch):
    test_log_dir = tmp_path / "test_logs"
    monkeypatch.setattr(settings, "LOG_DIR", str(test_log_dir))
    monkeypatch.setattr(settings, "LOG_LEVEL", "DEBUG")

    setup_logging()

    root_logger = logging.getLogger()
    assert len(root_logger.handlers) == 3  # console, app.log, error.log

    # Emit test logs
    logger = logging.getLogger("test_logger")
    logger.info("Test info line")
    logger.error("Test error line")

    # Flush handlers
    for h in root_logger.handlers:
        h.flush()

    app_log = test_log_dir / "app.log"
    error_log = test_log_dir / "error.log"

    assert app_log.exists()
    assert error_log.exists()

    app_content = app_log.read_text(encoding="utf-8")
    error_content = error_log.read_text(encoding="utf-8")

    assert "Test info line" in app_content
    assert "Test error line" in app_content
    assert "Test info line" not in error_content
    assert "Test error line" in error_content


def test_request_logging_middleware_and_traceback_capture(tmp_path, monkeypatch):
    test_log_dir = tmp_path / "app_logs"
    monkeypatch.setattr(settings, "LOG_DIR", str(test_log_dir))
    monkeypatch.setattr(settings, "LOG_LEVEL", "INFO")

    setup_logging()

    test_app = FastAPI()
    test_app.add_middleware(RequestLoggingMiddleware)
    register_exception_handlers(test_app)

    @test_app.get("/ping")
    def ping():
        return {"ping": "pong"}

    @test_app.get("/crash")
    def crash():
        raise RuntimeError("Simulated critical system failure")

    with TestClient(test_app, raise_server_exceptions=False) as client:
        # 1. Normal request tracing
        res_ok = client.get("/ping", headers={"X-Request-ID": "req_custom_999"})
        assert res_ok.status_code == 200
        assert res_ok.headers.get("X-Request-ID") == "req_custom_999"
        assert "X-Process-Time" in res_ok.headers

        # 2. Crash request and unhandled exception handling
        res_err = client.get("/crash")
        assert res_err.status_code == 500
        err_body = res_err.json()
        assert err_body["success"] is False
        assert err_body["error"]["code"] == "INTERNAL_SERVER_ERROR"
        req_id = err_body["error"]["request_id"]
        assert req_id is not None
        assert req_id == res_err.headers.get("X-Request-ID")

    # Flush root logger handlers
    for h in logging.getLogger().handlers:
        h.flush()

    error_log = test_log_dir / "error.log"
    assert error_log.exists()
    error_content = error_log.read_text(encoding="utf-8")

    # Traceback and exception info must be present in error.log!
    assert "Simulated critical system failure" in error_content
    assert "RuntimeError" in error_content
    assert req_id in error_content
    assert "Traceback" in error_content
