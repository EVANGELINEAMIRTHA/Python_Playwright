import json
import logging
from functools import wraps
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar

from src.utils.langfuse import (
    LangfuseExportError,
    LocalLangfuseExporter,
    configured_exporter,
)

P = ParamSpec("P")
R = TypeVar("R")
logger = logging.getLogger("careerpilot.metrics")
_exporter: LocalLangfuseExporter | None = None


def configure_metrics_logging() -> None:
    global _exporter
    _exporter = None
    _exporter = configured_exporter()
    logging.basicConfig(level=logging.WARNING)
    logger.setLevel(logging.INFO)


def record_metric(event: str, **fields: str | int | float | None) -> None:
    logger.info("%s", json.dumps({"event": event, **fields}, separators=(",", ":")))
    if _exporter is not None:
        try:
            _exporter.export(event, fields)
        except LangfuseExportError as exc:
            logger.warning("Local Langfuse telemetry failed: %s", exc)


def timed_operation(event: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def measured(*args: P.args, **kwargs: P.kwargs) -> R:
            start = perf_counter()
            outcome = "error"
            try:
                result = function(*args, **kwargs)
                outcome = "ok"
                return result
            finally:
                record_metric(
                    event,
                    outcome=outcome,
                    duration_ms=round((perf_counter() - start) * 1000, 3),
                )

        return measured

    return decorate
