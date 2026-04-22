"""SIR — Single-Input-Reasoning SDK."""

from sir.compiler import CompiledDAG
from sir.core import SIR
from sir.federation import Federation
from sir.tool import tool
from sir.models import StepResult, GraphResult

__version__ = "0.0.4"
__all__ = ["SIR", "tool", "Federation", "CompiledDAG", "StepResult", "GraphResult"]
