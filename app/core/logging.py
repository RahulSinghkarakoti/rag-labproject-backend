import logging
import sys
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import settings

# Global async context for request correlation ID
request_id_ctx: ContextVar[str | None] = ContextVar("request_id_ctx", default=None)


def get_request_id() -> str | None:
    """Retrieve current request ID from async context."""
    return request_id_ctx.get()


def set_request_id(request_id: str | None) -> None:
    """Set the correlation request ID in async context."""
    request_id_ctx.set(request_id)


class ContextualLogFilter(logging.Filter):
    """Injects request_id from contextvars into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class ColoredConsoleFormatter(logging.Formatter):
    """High-contrast ANSI colored log formatter for developer terminals."""

    # ANSI Colors
    RESET = "\x1b[0m"
    DIM = "\x1b[2m"
    GREY = "\x1b[90m"
    CYAN = "\x1b[36m"
    GREEN = "\x1b[32m"
    YELLOW = "\x1b[33m"
    RED = "\x1b[31m"
    BOLD_RED = "\x1b[1;31m"
    MAGENTA = "\x1b[35m"

    LEVEL_COLORS = {
        logging.DEBUG: CYAN,
        logging.INFO: GREEN,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }

    def format(self, record: logging.LogRecord) -> str:
        level_color = self.LEVEL_COLORS.get(record.levelno, self.RESET)
        levelname = f"{level_color}{record.levelname:<8}{self.RESET}"

        asctime = f"{self.GREY}{self.formatTime(record, '%Y-%m-%d %H:%M:%S')}{self.RESET}"
        req_id = getattr(record, "request_id", "-")
        req_part = f"{self.MAGENTA}[{req_id}]{self.RESET}" if req_id != "-" else f"{self.DIM}[-]{self.RESET}"
        name = f"{self.CYAN}{record.name}{self.RESET}"
        message = record.getMessage()

        header = f"{asctime} | {levelname} | {req_part} | {name}: {message}"

        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            header = f"{header}\n{record.exc_text}"
        elif record.stack_info:
            header = f"{header}\n{self.formatStack(record.stack_info)}"

        return header


def setup_logging() -> None:
    """Configure root logger with colored console and rotating file handlers."""
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    root_logger.setLevel(log_level)

    # Avoid adding duplicate handlers on hot reload
    root_logger.handlers.clear()

    context_filter = ContextualLogFilter()

    # 1. Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.addFilter(context_filter)

    # Enable colored output if configured and outputting to a terminal or forced
    if settings.LOG_ENABLE_CONSOLE_COLORS and (sys.stdout.isatty() or not sys.platform.startswith("win")):
        console_handler.setFormatter(ColoredConsoleFormatter())
    else:
        plain_format = "%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s"
        console_handler.setFormatter(logging.Formatter(plain_format, datefmt="%Y-%m-%d %H:%M:%S"))

    root_logger.addHandler(console_handler)

    # 2. General File Handler (INFO and above)
    app_log_path = log_dir / "app.log"
    file_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] [req:%(request_id)s] %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    app_file_handler = RotatingFileHandler(
        app_log_path,
        maxBytes=settings.LOG_FILE_MAX_BYTES,
        backupCount=settings.LOG_FILE_BACKUP_COUNT,
        encoding="utf-8",
    )
    app_file_handler.setLevel(logging.INFO)
    app_file_handler.addFilter(context_filter)
    app_file_handler.setFormatter(file_formatter)
    root_logger.addHandler(app_file_handler)

    # 3. Dedicated Error File Handler (ERROR and CRITICAL only, full tracebacks)
    error_log_path = log_dir / "error.log"
    error_file_handler = RotatingFileHandler(
        error_log_path,
        maxBytes=settings.LOG_FILE_MAX_BYTES,
        backupCount=settings.LOG_FILE_BACKUP_COUNT,
        encoding="utf-8",
    )
    error_file_handler.setLevel(logging.ERROR)
    error_file_handler.addFilter(context_filter)
    error_file_handler.setFormatter(file_formatter)
    root_logger.addHandler(error_file_handler)

    # Suppress verbose third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
