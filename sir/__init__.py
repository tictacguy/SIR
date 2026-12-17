"""SIR: Single-Input-Reasoning SDK."""

from sir.compiler import CompiledDAG
from sir.core import SIR
from sir.errors import (
    CompiledDAGError,
    GraphValidationError,
    PlanningError,
    ProviderError,
    SIRError,
    ToolArgumentError,
)
from sir.federation import Federation
from sir.tool import tool
from sir.models import StepResult, GraphResult

__version__ = "0.0.4"
__all__ = [
    "SIR", "tool", "Federation", "CompiledDAG", "StepResult", "GraphResult",
    "SIRError", "PlanningError", "GraphValidationError", "ProviderError", "ToolArgumentError", "CompiledDAGError",
]
