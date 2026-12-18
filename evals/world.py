"""A small deterministic world with tools whose answers can be checked.

Every tool is a pure function of its arguments, so each task has one correct
answer. Two optional effects make the setup closer to real tool use:

* ``latency``: a fixed per-tool delay (in seconds, deterministic), so wall-clock
  time reflects how much work an agent runs in parallel.
* ``fault_rate``: the probability that a call raises a transient error. Whether
  a given call fails depends only on (seed, tool, args, attempt number), so a
  run is reproducible even when tools execute concurrently.
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
import threading
import time
from dataclasses import dataclass, field

from sir.tool import ToolSpec

EMPLOYEES = {
    "alice": {"office": "Oslo", "manager": "carol", "salary_eur": 64000},
    "bob": {"office": "Lisbon", "manager": "carol", "salary_eur": 51000},
    "carol": {"office": "Berlin", "manager": "dave", "salary_eur": 88000},
    "dave": {"office": "Berlin", "manager": "dave", "salary_eur": 120000},
    "erin": {"office": "Madrid", "manager": "carol", "salary_eur": 57000},
    "frank": {"office": "Oslo", "manager": "erin", "salary_eur": 43000},
    "grace": {"office": "Toronto", "manager": "dave", "salary_eur": 99000},
}
PROJECTS = {
    "atlas": ["alice", "bob", "erin"],
    "borealis": ["frank", "grace"],
    "cygnus": ["carol", "alice", "grace", "bob"],
}
WEATHER_C = {"Oslo": -3, "Lisbon": 17, "Berlin": 4, "Madrid": 12, "Toronto": -8}
# Value of 1 unit of the currency in EUR.
EUR_PER_UNIT = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17, "NOK": 0.085, "CAD": 0.68}

LATENCY_S = {
    "get_office": 0.30, "get_manager": 0.30, "get_salary": 0.40,
    "get_project_members": 0.40, "get_weather": 0.50,
    "convert_currency": 0.20, "calculate": 0.05,
}


class ToolError(RuntimeError):
    """Transient failure injected by the harness."""


def _office(employee: str) -> str:
    """Return the city of the office where an employee works."""
    return EMPLOYEES[employee.strip().lower()]["office"]


def _manager(employee: str) -> str:
    """Return the username of an employee's manager."""
    return EMPLOYEES[employee.strip().lower()]["manager"]


def _salary(employee: str) -> int:
    """Return an employee's yearly salary in EUR."""
    return EMPLOYEES[employee.strip().lower()]["salary_eur"]


def _members(project: str) -> list:
    """Return the usernames of the members of a project."""
    return list(PROJECTS[project.strip().lower()])


def _weather(city: str) -> int:
    """Return the current temperature of a city in degrees Celsius."""
    return WEATHER_C[city.strip().title()]


def _convert(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount between currencies (EUR, USD, GBP, NOK, CAD)."""
    eur = float(amount) * EUR_PER_UNIT[from_currency.strip().upper()]
    return round(eur / EUR_PER_UNIT[to_currency.strip().upper()], 2)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def _calc(expression: str) -> float:
    """Evaluate an arithmetic expression with + - * / and parentheses."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"unsupported expression: {expression!r}")
    return round(float(ev(ast.parse(str(expression), mode="eval").body)), 2)


_IMPL = {
    "get_office": _office, "get_manager": _manager, "get_salary": _salary,
    "get_project_members": _members, "get_weather": _weather,
    "convert_currency": _convert, "calculate": _calc,
}


@dataclass
class World:
    seed: int = 0
    fault_rate: float = 0.0
    latency: bool = False
    calls: list = field(default_factory=list)
    _attempts: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _should_fail(self, name: str, kwargs: dict) -> bool:
        if self.fault_rate <= 0:
            return False
        key = f"{name}:{json.dumps(kwargs, sort_keys=True, default=str)}"
        with self._lock:
            attempt = self._attempts.get(key, 0)
            self._attempts[key] = attempt + 1
        h = hashlib.sha256(f"{self.seed}:{key}:{attempt}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64 < self.fault_rate

    def tools(self, names: list[str]) -> list[ToolSpec]:
        specs = []
        for name in names:
            impl = _IMPL[name]

            def fn(_impl=impl, _name=name, **kwargs):
                if self.latency:
                    time.sleep(LATENCY_S[_name])
                failed = self._should_fail(_name, kwargs)
                with self._lock:
                    self.calls.append((_name, kwargs, failed))
                if failed:
                    raise ToolError(f"{_name} temporarily unavailable, try again")
                return _impl(**kwargs)

            spec = ToolSpec(impl, name=name)  # schema and docs from the implementation
            spec.fn, spec.is_async = fn, False
            specs.append(spec)
        return specs
