"""@tool decorator: extracts JSON-schema from function signatures."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Union, get_origin, get_type_hints

from sir.errors import ToolArgumentError

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


# Annotations whose values are checked before a call. Anything else (Any,
# Optional, unions, custom classes, no annotation) is passed through as is.
_CHECKED_TYPES = (str, int, float, bool, list, dict)
_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


class ToolSpec:
    __slots__ = ("fn", "name", "description", "schema", "is_async", "required", "dangerous",
                 "_params", "_hints", "_open")

    def __init__(self, fn: Callable, name: str | None = None, description: str | None = None,
                 required: bool = True, dangerous: bool = False):
        self.fn = fn
        self.name = name or fn.__name__
        self.description = description or (fn.__doc__ or "").strip() or f"Tool: {self.name}"
        self.is_async = asyncio.iscoroutinefunction(fn)
        self.schema = self._extract_schema(fn)
        self.required = required
        self.dangerous = dangerous
        params = inspect.signature(fn).parameters
        self._params = {n: p for n, p in params.items() if p.kind not in _VARIADIC and n not in ("self", "cls")}
        self._hints = get_type_hints(fn)
        self._open = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    @staticmethod
    def _extract_schema(fn: Callable) -> dict[str, Any]:
        hints = get_type_hints(fn)
        sig = inspect.signature(fn)
        props: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in sig.parameters.items():
            if pname in ("self", "cls") or param.kind in _VARIADIC:
                continue
            ptype = hints.get(pname, str)
            origin = getattr(ptype, "__origin__", None)
            json_type = _TYPE_MAP.get(origin or ptype, "string")
            props[pname] = {"type": json_type}
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        return {"properties": props, "required": required}

    def validate_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Check arguments against the function signature before a call.

        Returns the arguments, with two lossless conversions: an int for a
        ``float`` parameter becomes a float, and an int or float for a ``str``
        parameter becomes its string form. Raises ``ToolArgumentError`` for a
        missing required parameter, an unknown parameter (unless the function
        takes ``**kwargs``) or a value of the wrong basic type.
        """
        problems: list[str] = []
        missing = [n for n, p in self._params.items() if p.default is inspect.Parameter.empty and n not in args]
        if missing:
            problems.append(f"missing required parameter(s): {', '.join(missing)}")
        if not self._open:
            unknown = [n for n in args if n not in self._params]
            if unknown:
                problems.append(f"unknown parameter(s): {', '.join(unknown)}")

        checked = dict(args)
        for name, value in args.items():
            expected = get_origin(self._hints.get(name)) or self._hints.get(name)
            if name not in self._params or expected not in _CHECKED_TYPES:
                continue
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if expected is float and is_number:
                checked[name] = float(value)
            elif expected is str and is_number:
                checked[name] = str(value)
            elif isinstance(value, bool) and expected in (int, float):
                problems.append(f"'{name}' expects {_TYPE_MAP[expected]}, got boolean")
            elif not isinstance(value, expected):
                problems.append(f"'{name}' expects {_TYPE_MAP[expected]}, got {type(value).__name__}")

        if problems:
            raise ToolArgumentError(f"Invalid arguments for tool '{self.name}': {'; '.join(problems)}")
        return checked

    async def __call__(self, **kwargs: Any) -> Any:
        kwargs = self.validate_args(kwargs)
        if self.is_async:
            return await self.fn(**kwargs)
        return await asyncio.to_thread(self.fn, **kwargs)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.schema}


def tool(fn: Callable | None = None, *, name: str | None = None, description: str | None = None,
         required: bool = True, dangerous: bool = False):
    """Decorator to register a function as a SIR tool.

    Args:
        required: If True (default), this tool MUST be used in strict mode.
                  If False, the tool is optional (only used in strict mode).
        dangerous: Mark a tool whose calls need approval, for example one that
            deletes files, sends messages or spends money. Every call of a
            dangerous tool goes to the ``approve`` callback of ``SIR`` (or of
            ``run_compiled``) first, and runs only if the callback returns
            ``True``. Without a callback the call is denied.
    """
    def wrap(f: Callable) -> ToolSpec:
        return ToolSpec(f, name=name, description=description, required=required, dangerous=dangerous)

    if fn is not None:
        return wrap(fn)
    return wrap


@dataclass(frozen=True)
class ToolApprovalRequest:
    """A call of a dangerous tool waiting for approval.

    Attributes:
        tool: name of the tool.
        args: the arguments the tool will receive, after references to other
            steps were replaced. They come from the model and from other
            tools: check them as untrusted input.
        step_id: id of the plan step making the call, if there is one.
    """

    tool: str
    args: dict[str, Any]
    step_id: str | None = None


Approver = Callable[[ToolApprovalRequest], Union[bool, Awaitable[bool]]]
"""Approval callback: returns ``True`` to run the call. It may be async."""
