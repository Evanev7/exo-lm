import logging
import sys

from hypercorn import Config
from hypercorn.logging import Logger as HypercornLogger
from loguru import logger

__all__ = ["InterceptLogger", "logger", "logger_setup"]


class InterceptLogger(HypercornLogger):
    """Hypercorn's errors, sent to loguru"""

    def __init__(self, config: Config):
        super().__init__(config)
        assert self.error_logger
        self.error_logger.handlers = [_InterceptHandler()]
        self.error_logger.propagate = False


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        level: str | int
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        logger.opt(depth=3, exception=record.exc_info).log(level, record.getMessage())


def logger_setup(verbosity: int = 0, prefix: str = "") -> None:
    """Log to stderr: warnings and errors with -q (verbosity -1), info by default, debug with
    -v. `prefix` starts every line (the rank, when the model has several)."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    logger.remove()
    # Send the standard library's loggers to loguru
    logging.basicConfig(handlers=[_InterceptHandler()], level=logging.INFO)

    level = "WARNING" if verbosity < 0 else "INFO" if verbosity == 0 else "DEBUG"
    where = " | {name}:{function}:{line}" if verbosity > 0 else ""
    # The process's own stderr, whatever sys.stderr has since been pointed at
    assert sys.__stderr__ is not None
    logger.add(
        sys.__stderr__,
        format=f"[ {prefix}{{time:YYYY-MM-DD HH:mm:ss.SSS}} | <level>{{level: <8}}</level>{where} ] <level>{{message}}</level>",
        level=level,
        # Tracebacks without every frame's variables: a prompt is one of them
        diagnose=False,
    )
