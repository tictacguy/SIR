"""Optional OpenTelemetry spans.

Install the ``otel`` extra (``pip install 'sir-agent[otel]'``) and configure
an OpenTelemetry SDK in your application: SIR then reports a span for each
run, each planning attempt, each LLM call, each step and each tool call,
under the tracer named ``sir``. Without the extra, or without an SDK, this
module does nothing.

Spans carry metadata only, like log records at INFO: ids, tool names,
statuses, counts and token numbers. Never prompts, model output, tool
arguments or tool results.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

_tracer: Any = None
_checked = False


def _get_tracer() -> Any:
    global _tracer, _checked
    if not _checked:
        _checked = True
        try:
            from opentelemetry import trace
        except ImportError:
            _tracer = None
        else:
            _tracer = trace.get_tracer("sir")
    return _tracer


class _NoSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        pass

    def record_error(self, exc: BaseException) -> None:
        pass


class _Span:
    def __init__(self, span: Any):
        self._span = span

    def set_attribute(self, key: str, value: Any) -> None:
        if value is not None:
            self._span.set_attribute(key, value)

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        for key, value in attributes.items():
            self.set_attribute(key, value)

    def record_error(self, exc: BaseException) -> None:
        # The type only: exception messages can quote tool output or prompts
        from opentelemetry.trace import Status, StatusCode

        self._span.set_attribute("error.type", type(exc).__name__)
        self._span.set_status(Status(StatusCode.ERROR))


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[_NoSpan | _Span]:
    """Open a span named ``name`` as a child of the current one.

    Attributes with a None value are left out. An exception leaving the block
    marks the span as failed, with ``error.type`` and no message.
    """
    tracer = _get_tracer()
    if tracer is None:
        yield _NoSpan()
        return
    # Exceptions are recorded by hand, without their message
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as otel_span:
        wrapped = _Span(otel_span)
        wrapped.set_attributes(attributes)
        try:
            yield wrapped
        except BaseException as exc:
            wrapped.record_error(exc)
            raise
