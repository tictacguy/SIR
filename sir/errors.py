"""Exceptions raised by SIR.

Every exception that SIR raises on purpose derives from ``SIRError``, so
``except SIRError`` catches all of them. Tool failures are not raised: they
are recorded on the result (``StepResult.status == StepStatus.FAILED``) and
can trigger self-healing.
"""

from __future__ import annotations


class SIRError(Exception):
    """Base class for all SIR exceptions."""


class PlanningError(SIRError):
    """The planner did not produce a usable action graph."""


class GraphValidationError(PlanningError):
    """The model output could not be parsed or validated as an action graph.

    Raised by ``run``, ``arun``, ``arun_stream`` and ``compile`` when every
    planning attempt returned output that is not a valid graph, for example
    no JSON object, only unknown tools, or a cycle that cannot be repaired.
    """


class ProviderError(SIRError):
    """The LLM provider failed while planning.

    Raised when every planning attempt failed inside ``provider.generate``
    (network error, timeout, authentication, empty response). The original
    exception is available as ``__cause__``. Failures of the optional
    reasoning and self-healing calls are logged and do not raise.
    """


class ToolArgumentError(SIRError, TypeError):
    """Arguments for a tool do not match its signature.

    Raised by ``ToolSpec.__call__`` before the tool function runs: a required
    parameter is missing, a parameter is unknown, or a value has the wrong
    basic type. During a run it is not propagated: the step is marked as
    failed with this message, without retries, and self-healing may repair it.
    """


class CompiledDAGError(SIRError, ValueError):
    """A compiled ``.sirx`` DAG cannot be loaded or run.

    Raised for a file that is not a ``.sirx`` file, a newer format version,
    or a run that lacks tools the DAG needs. Also a ``ValueError``, as before.
    """
