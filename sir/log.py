"""Structured logging for SIR.

Every record from the ``sir`` logger carries two extra attributes:

- ``sir_run_id``: the id of the run that produced it (``GraphResult.run_id``),
  or None outside a run;
- ``sir_event``: a short name such as ``plan.ready`` or ``step.failed`` for
  the records listed in the README, None for the others.

Events can carry more fields, all prefixed with ``sir_`` (for example
``sir_step_id``). ``JsonFormatter`` writes each record as one JSON line.
"""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Iterator

logger = logging.getLogger("sir")

_run_id: ContextVar[str | None] = ContextVar("sir_run_id", default=None)


class _RunContext(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "sir_run_id"):
            record.sir_run_id = _run_id.get()
        if not hasattr(record, "sir_event"):
            record.sir_event = None
        return True


logger.addFilter(_RunContext())


@contextmanager
def run_context() -> Iterator[str]:
    """Give the current task, and the tasks it starts, a new run id."""
    run_id = uuid.uuid4().hex[:12]
    token = _run_id.set(run_id)
    try:
        yield run_id
    finally:
        try:
            _run_id.reset(token)
        except ValueError:
            # An async generator closed from another context (for example
            # by the event loop after the consumer stopped early)
            pass


def event(name: str, message: str, *args: Any, level: int = logging.INFO, **fields: Any) -> None:
    """Log a structured event. ``fields`` become ``sir_<name>`` attributes."""
    extra = {"sir_event": name, **{f"sir_{key}": value for key, value in fields.items()}}
    logger.log(level, message, *args, extra=extra, stacklevel=2)


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line.

    Keys: ``time`` (UTC, ISO 8601), ``level``, ``logger``, ``message``, and
    every ``sir_*`` attribute without the prefix (``run_id``, ``event``, ...).
    Exceptions are included as ``exc_info`` text.

    Usage::

        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logging.getLogger("sir").addHandler(handler)
    """

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key.startswith("sir_"):
                data[key[4:]] = value
        if record.exc_info:
            data["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)
