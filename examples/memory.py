"""Evolutionary memory: the second run of a similar task starts from the stored plan.

Run it with ``python examples/memory.py``. The memory file goes to a
temporary directory. Without an embedding model, SIR matches prompts with a
built-in character-trigram embedding.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripted import ScriptedProvider

from sir import SIR, tool


@tool
def weather(city: str) -> str:
    """Current weather in a city."""
    return {"Lisbon": "sunny, 21 C", "Oslo": "snow, -3 C"}.get(city, "unknown")


def plan_for(city: str) -> dict:
    return {"s": [{"id": "s1", "t": "weather", "a": {"city": city}}], "fs": "s1"}


with tempfile.TemporaryDirectory() as tmp:
    memory_path = Path(tmp) / "dags.bin"
    # One planning call per run: the model still writes the plan the second
    # time, but its prompt now includes the stored plan and its scores.
    provider = ScriptedProvider(plan_for("Lisbon"), plan_for("Lisbon"))
    sir = SIR(provider=provider, memory_path=memory_path, enable_reasoning=False)

    first = sir.run("What is the weather in Lisbon?", tools=[weather])
    second = sir.run("What's the weather in Lisbon?", tools=[weather])

    print("first run:  from memory =", first.from_memory, "->", first.final_result)
    print("second run: from memory =", second.from_memory, "->", second.final_result)
    print("memory file:", memory_path.name, memory_path.stat().st_size, "bytes")
    assert not first.from_memory and second.from_memory
