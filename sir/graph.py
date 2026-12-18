"""Graph parsing, validation, and condition evaluation."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Iterable

from sir.errors import GraphValidationError
from sir.log import event
from sir.models import ActionGraph, Condition, Step

logger = logging.getLogger("sir")




# ── Alias expansion (compact LLM output → full model keys) ─────────

_STEP_ALIASES = {"t": "tool", "a": "args", "d": "depends_on", "c": "condition", "f": "foreach", "r": "retry", "alt": "alternatives", "sel": "select"}
_ALT_ALIASES = {"t": "tool", "a": "args"}
_COND_ALIASES = {"op": "operator", "val": "value"}
_ROOT_ALIASES = {"s": "steps", "fs": "final_step", "ps": "prior_scores", "nr": "needs_reasoning"}
_SCORE_ALIASES = {"sid": "step_id", "sc": "score", "n": "note"}


def _expand_condition(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    return {_COND_ALIASES.get(k, k): v for k, v in c.items()}


def _expand_alt(a: dict) -> dict:
    return {_ALT_ALIASES.get(k, k): v for k, v in a.items()}


def _expand_step(s: dict) -> dict:
    out = {}
    for k, v in s.items():
        key = _STEP_ALIASES.get(k, k)
        if key == "condition" and v is not None:
            v = _expand_condition(v)
        elif key == "alternatives" and isinstance(v, list):
            v = [_expand_alt(a) if isinstance(a, dict) else a for a in v]
        elif key == "depends_on" and isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]  # coerce "s1,s2" → ["s1", "s2"]
        out[key] = v
    return out


def _expand_score(s: dict) -> dict:
    return {_SCORE_ALIASES.get(k, k): v for k, v in s.items()}


def _expand_aliases(data: dict) -> dict:
    out = {}
    for k, v in data.items():
        key = _ROOT_ALIASES.get(k, k)
        if key == "steps" and isinstance(v, list):
            v = [_expand_step(s) for s in v]
        elif key == "prior_scores" and isinstance(v, list):
            v = [_expand_score(s) for s in v]
        out[key] = v
    return out


# ── Robust JSON extraction ──────────────────────────────────────────

_GRAPH_KEYS = ("s", "steps")


def _iter_json_objects(text: str):
    """Yield every top-level ``{...}`` block that parses as a JSON object, in order.

    Braces inside JSON strings are ignored, so a value such as ``"a}b"`` does not
    end the block early.
    """
    depth, start, in_string, escaped = 0, None, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    yield obj
                start = None


def _extract_json_object(raw: str) -> tuple[dict, int]:
    """Extract the action graph from raw model output, tolerating surrounding text.

    Returns the object and the number of JSON objects found in the output.

    Reasoning models often write their thoughts first, sometimes quoting pieces of
    the plan as JSON, and end the reasoning with ``</think>``. Everything up to the
    last ``</think>`` is dropped. Among the remaining JSON objects, the last one that
    looks like a graph (has ``s`` or ``steps``) wins; if none does, the first valid
    object is returned as before.
    """
    text = raw
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.strip()
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)

    # Try direct parse first
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data, 1
    except json.JSONDecodeError:
        pass

    objects = list(_iter_json_objects(text))
    graphs = [o for o in objects if any(k in o for k in _GRAPH_KEYS)]
    if graphs:
        return graphs[-1], len(objects)
    if objects:
        return objects[0], len(objects)
    raise GraphValidationError(f"No valid JSON object found in LLM output ({len(raw)} chars)")


# ── Parsing ─────────────────────────────────────────────────────────

_ROOT_KEYS = set(_ROOT_ALIASES.values())


def _step_id(value: Any) -> Any:
    """``2`` becomes ``"s2"``; anything else is left for validation."""
    return f"s{value}" if type(value) is int else value


def _repair_plan(data: dict, objects: int) -> list[str]:
    """Fix two shapes small models often produce; return what was repaired.

    - ``bare_step``: a single step without the ``s`` list, for example
      ``{"t": "search", "a": {...}}``. It becomes a plan of one step, with id
      ``s1`` if it has none. Root keys found in it (``fs``, ``nr``, ``ps``)
      stay at the root. Only when it is the one JSON object in the output:
      several bare steps, or a list of steps, would lose all but one step.
    - ``numeric_ids``: integer step ids, dependencies or ``fs`` become
      ``"sN"``, the form ``$sN.result`` references use.

    Nothing else is changed: other malformed plans are rejected as before.
    Values are only moved or renamed, never evaluated.
    """
    repairs = []
    if "steps" not in data and ("t" in data or "tool" in data) and objects == 1:
        step = _expand_step({k: v for k, v in data.items() if k not in _ROOT_KEYS})
        step.setdefault("id", "s1")
        root = {k: v for k, v in data.items() if k in _ROOT_KEYS}
        data.clear()
        data.update(root, steps=[step])
        repairs.append("bare_step")

    numeric = False
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            if type(step.get("id")) is int:
                step["id"], numeric = _step_id(step["id"]), True
            deps = step.get("depends_on")
            if isinstance(deps, list) and any(type(d) is int for d in deps):
                step["depends_on"], numeric = [_step_id(d) for d in deps], True
    if type(data.get("final_step")) is int:
        data["final_step"], numeric = _step_id(data["final_step"]), True
    if numeric:
        repairs.append("numeric_ids")
    return repairs


def parse_graph(raw: str) -> ActionGraph:
    """Parse model output into a graph.

    Logs a ``plan.repaired`` event (INFO, with the kind of repair only) for
    each repair made by ``_repair_plan``.
    """
    found, objects = _extract_json_object(raw)
    data = _expand_aliases(found)
    for repair in _repair_plan(data, objects):
        event("plan.repaired", "Plan repaired: %s", repair, repair=repair)

    # Auto-infer final_step if missing: last step with no dependents
    if not data.get("final_step"):
        steps = data.get("steps", [])
        if steps:
            all_ids = {s.get("id") or s.get("id") for s in steps}
            depended_on = set()
            for s in steps:
                for d in s.get("depends_on", []):
                    depended_on.add(d)
            leaf_ids = all_ids - depended_on
            # Pick the last leaf in order
            for s in reversed(steps):
                if s.get("id") in leaf_ids:
                    data["final_step"] = s["id"]
                    break

    return ActionGraph.model_validate(data)


def graph_tools(graph: ActionGraph) -> set[str]:
    """Names of all tools a graph can call, alternatives included."""
    return {s.tool for s in graph.steps} | {a.tool for s in graph.steps for a in s.alternatives}


# ── Validation (lenient mode: fix what we can, reject only fatal) ───

def validate_graph(graph: ActionGraph, tool_names: set[str], max_steps: int | None = None,
                   external: Iterable[str] = ()) -> None:
    """Repair what can be repaired in place; raise GraphValidationError otherwise.

    Steps and alternatives that name unknown tools are removed, unknown
    dependencies dropped, duplicate ids removed, cycles broken. A graph with
    no valid step, or with more than ``max_steps`` steps, is rejected.
    ``external`` names steps outside the graph, from an earlier run, that its
    steps may depend on: those dependencies are kept.
    """
    # Remove steps with unknown tools instead of crashing
    valid_steps = []
    for step in graph.steps:
        if step.tool not in tool_names:
            logger.warning("Removing step %s: unknown tool '%s'", step.id, step.tool)
            continue
        # Alternatives may only use known tools too
        for alt in step.alternatives:
            if alt.tool not in tool_names:
                logger.warning("Removing alternative '%s' of step %s: unknown tool", alt.tool, step.id)
        step.alternatives = [a for a in step.alternatives if a.tool in tool_names]
        valid_steps.append(step)
    graph.steps = valid_steps
    known = {s.id for s in graph.steps} | set(external)

    # Drop dependencies on unknown or removed steps, and repeated ones
    for step in graph.steps:
        step.depends_on = [d for d in dict.fromkeys(step.depends_on) if d in known]

    if not graph.steps:
        raise GraphValidationError("No valid steps after filtering unknown tools")
    if max_steps is not None and len(graph.steps) > max_steps:
        raise GraphValidationError(f"Plan has {len(graph.steps)} steps, max_steps is {max_steps}")

    # Remove duplicate step IDs (keep first)
    seen_ids: set[str] = set()
    deduped: list[Step] = []
    for s in graph.steps:
        if s.id in seen_ids:
            logger.warning("Removing duplicate step ID: %s", s.id)
            continue
        seen_ids.add(s.id)
        deduped.append(s)
    graph.steps = deduped
    ids = {s.id for s in graph.steps}

    # Fix final_step
    if not graph.final_step or graph.final_step not in ids:
        # Pick the deepest leaf node (most dependencies upstream)
        depended_on = set()
        for s in graph.steps:
            depended_on.update(s.depends_on)
        leaves = [s for s in graph.steps if s.id not in depended_on]
        graph.final_step = leaves[-1].id if leaves else graph.steps[-1].id

    # Break cycles by removing the back-edge
    try:
        _detect_cycles(graph.steps, known)
    except GraphValidationError:
        logger.warning("Cycle detected, attempting repair")
        graph.steps = _break_cycles(graph.steps)
        _detect_cycles(graph.steps, known)  # re-validate


def _check_dependencies(steps: list[Step], external: Iterable[str] = ()) -> None:
    ids = {s.id for s in steps} | set(external)
    for s in steps:
        unknown = [d for d in s.depends_on if d not in ids]
        if unknown:
            raise GraphValidationError(f"Step '{s.id}' depends on unknown step(s): {', '.join(unknown)}")


def _detect_cycles(steps: list[Step], external: Iterable[str] = ()) -> None:
    _check_dependencies(steps, external)
    ids = {s.id for s in steps}
    adj: dict[str, list[str]] = {s.id: [d for d in s.depends_on if d in ids] for s in steps}
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {sid: WHITE for sid in adj}

    def dfs(node: str) -> None:
        color[node] = GRAY
        for nb in adj.get(node, []):
            if color[nb] == GRAY:
                raise GraphValidationError(f"Cycle detected involving '{nb}'")
            if color[nb] == WHITE:
                dfs(nb)
        color[node] = BLACK

    for sid in adj:
        if color[sid] == WHITE:
            dfs(sid)


def _break_cycles(steps: list[Step]) -> list[Step]:
    """Remove back-edges to break cycles. Preserves as many deps as possible."""
    adj: dict[str, list[str]] = {s.id: list(s.depends_on) for s in steps}
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {sid: WHITE for sid in adj}
    back_edges: list[tuple[str, str]] = []

    def dfs(node: str) -> None:
        color[node] = GRAY
        for nb in adj.get(node, []):
            if color.get(nb) == GRAY:
                back_edges.append((node, nb))
            elif color.get(nb, WHITE) == WHITE:
                dfs(nb)
        color[node] = BLACK

    for sid in adj:
        if color[sid] == WHITE:
            dfs(sid)

    step_map = {s.id: s for s in steps}
    for src, dst in back_edges:
        if src in step_map:
            step_map[src].depends_on = [d for d in step_map[src].depends_on if d != dst]
            logger.warning("Broke cycle: removed %s -> %s", src, dst)

    return steps


def topological_sort(steps: list[Step], external: Iterable[str] = ()) -> list[list[Step]]:
    """Group steps in layers: each step comes after all of its dependencies.

    Within a layer, steps keep their plan order, so the result does not
    depend on hashing. Raises ``GraphValidationError`` on a cycle or on a
    dependency that names no step. A repeated dependency counts once.
    Dependencies on ``external`` steps, which finished in an earlier run,
    count as met.
    """
    external = set(external)
    _check_dependencies(steps, external)
    deps = {s.id: set(s.depends_on) - external for s in steps}
    layers: list[list[Step]] = []
    remaining = list(steps)
    done: set[str] = set()

    while remaining:
        layer = [s for s in remaining if deps[s.id] <= done]
        if not layer:
            blocked = ", ".join(s.id for s in remaining)
            raise GraphValidationError(f"Dependency cycle; steps that cannot run: {blocked}")
        layers.append(layer)
        done.update(s.id for s in layer)
        remaining = [s for s in remaining if s.id not in done]

    return layers


# ── Variable resolution ─────────────────────────────────────────────

# One pass over both kinds of reference, so text that a substitution inserts
# is never scanned again: an item containing "$s1.result" stays literal.
_TOKEN_PATTERN = re.compile(r"\$item(?![A-Za-z0-9_])|\$s\d+(?:\.result)?")


def resolve_refs(value: Any, results: dict[str, Any]) -> Any:
    """Replace ``$sN``/``$sN.result`` and ``$item`` references in tool arguments.

    A reference that is the whole string keeps the referenced value's type.
    A reference inside a longer string is replaced with the value as text
    (``str(value)``). Nothing is evaluated: there are no expressions or format
    strings, and inserted text is not scanned for further references.
    References to values that do not exist are left as written.
    """
    if isinstance(value, str):
        if _TOKEN_PATTERN.fullmatch(value):
            resolved = _lookup(value, results)
            return value if resolved is _MISSING else resolved

        def _replace(m: re.Match) -> str:
            resolved = _lookup(m.group(0), results)
            return m.group(0) if resolved is _MISSING else str(resolved)

        return _TOKEN_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: resolve_refs(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, results) for v in value]
    return value


_MISSING = object()


def _lookup(token: str, results: dict[str, Any]) -> Any:
    if token == "$item":
        # A foreach item may legitimately be None.
        return results.get("$item", _MISSING)
    resolved = results.get(token[1:].split(".")[0])
    # A step result of None counts as missing, as before.
    return _MISSING if resolved is None else resolved


# ── Condition evaluation ────────────────────────────────────────────

def evaluate_condition(cond: Condition, results: dict[str, Any]) -> bool:
    ref_id = cond.ref[1:].split(".")[0]
    actual: Any = results.get(ref_id)
    op = cond.operator.lower()
    val: Any = cond.value

    ops = {
        "contains": lambda: val in str(actual),
        "not_contains": lambda: val not in str(actual),
        "equals": lambda: actual == val,
        "not_equals": lambda: actual != val,
        "gt": lambda: float(actual) > float(val),
        "lt": lambda: float(actual) < float(val),
        "gte": lambda: float(actual) >= float(val),
        "lte": lambda: float(actual) <= float(val),
        "not_empty": lambda: bool(actual),
        "is_empty": lambda: not bool(actual),
    }
    evaluator = ops.get(op)
    if not evaluator:
        return False  # Unknown op → skip instead of crash
    try:
        return evaluator()
    except (TypeError, ValueError):
        return False
