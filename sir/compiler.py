"""Compile-Once, Run-Anywhere DAG caching.

Serialises an optimised ActionGraph into a binary `.sirx` file (msgpack).
At runtime the compiled DAG is loaded and executed directly, with zero LLM calls.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import msgpack

from sir.errors import CompiledDAGError

from sir.models import ActionGraph, GraphResult

_MAGIC = b"SIRX"
_VERSION = 1


class CompiledDAG:
    """A frozen, LLM-free action graph ready for execution."""

    __slots__ = ("graph", "prompt", "tool_names", "compiled_at", "source_hash")

    def __init__(
        self,
        graph: ActionGraph,
        prompt: str,
        tool_names: list[str],
        compiled_at: float | None = None,
        source_hash: str = "",
    ):
        self.graph = graph
        self.prompt = prompt
        self.tool_names = tool_names
        self.compiled_at = compiled_at or time.time()
        self.source_hash = source_hash

    # ── Serialisation ───────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """Write compiled DAG to a `.sirx` binary file."""
        path = Path(path)
        payload = {
            "v": _VERSION,
            "prompt": self.prompt,
            "tool_names": self.tool_names,
            "compiled_at": self.compiled_at,
            "source_hash": self.source_hash,
            "graph": self.graph.model_dump(),
        }
        data = _MAGIC + msgpack.packb(payload, use_bin_type=True)
        path.write_bytes(data)
        return path

    @classmethod
    def load(cls, path: str | Path) -> CompiledDAG:
        """Load a compiled DAG from a `.sirx` file.

        The file is treated as untrusted input: it is decoded with msgpack
        (data only, no code), and its graph is checked against the
        ``ActionGraph`` schema. Any problem raises ``CompiledDAGError``.
        Which tools may run is decided by the caller (see ``run_compiled``),
        never by the file.
        """
        path = Path(path)
        raw = path.read_bytes()
        if not raw.startswith(_MAGIC):
            raise CompiledDAGError(f"Not a valid .sirx file: {path}")
        try:
            payload = msgpack.unpackb(raw[len(_MAGIC):], raw=False, strict_map_key=True)
        except Exception as exc:
            raise CompiledDAGError(f"Corrupt .sirx file {path}: {type(exc).__name__}") from exc
        if not isinstance(payload, dict):
            raise CompiledDAGError(f"Corrupt .sirx file {path}: not a map")
        version = payload.get("v", 0)
        if not isinstance(version, int) or version > _VERSION:
            raise CompiledDAGError(f"Unsupported .sirx version {version!r}")
        prompt, tool_names = payload.get("prompt"), payload.get("tool_names")
        if not isinstance(prompt, str) or not (
                isinstance(tool_names, list) and all(isinstance(t, str) for t in tool_names)):
            raise CompiledDAGError(f"Corrupt .sirx file {path}: bad prompt or tool list")
        try:
            graph = ActionGraph.model_validate(payload.get("graph"))
        except Exception as exc:
            raise CompiledDAGError(f"Corrupt .sirx file {path}: invalid graph") from exc
        compiled_at = payload.get("compiled_at", 0)
        source_hash = payload.get("source_hash", "")
        return cls(
            graph=graph,
            prompt=prompt,
            tool_names=tool_names,
            compiled_at=compiled_at if isinstance(compiled_at, (int, float)) else 0,
            source_hash=source_hash if isinstance(source_hash, str) else "",
        )


def compile_graph(
    graph: ActionGraph,
    prompt: str,
    tool_names: list[str],
) -> CompiledDAG:
    """Compile an optimised ActionGraph into a frozen executable."""
    source = f"{prompt}:{'|'.join(sorted(tool_names))}"
    return CompiledDAG(
        graph=graph,
        prompt=prompt,
        tool_names=tool_names,
        source_hash=hashlib.sha256(source.encode()).hexdigest()[:16],
    )
