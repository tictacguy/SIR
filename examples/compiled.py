"""Compile a plan once, then run it again and again without any LLM call.

Run it with ``python examples/compiled.py``. The .sirx file goes to a
temporary directory.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from scripted import ScriptedProvider

from sir import SIR, tool


@tool
def fetch_orders(customer: str) -> list[float]:
    """Order amounts of a customer, in euro."""
    return {"acme": [120.0, 80.0, 45.5]}.get(customer, [])


@tool
def add_vat(amounts: list[float]) -> float:
    """Total of the amounts with 22% VAT."""
    return round(sum(amounts) * 1.22, 2)


plan = {
    "s": [
        {"id": "s1", "t": "fetch_orders", "a": {"customer": "acme"}},
        {"id": "s2", "t": "add_vat", "a": {"amounts": "$s1.result"}, "d": ["s1"]},
    ],
    "fs": "s2",
}


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "invoice.sirx"
        sir = SIR(provider=ScriptedProvider(plan), enable_memory=False)
        # The only LLM call: planning
        await sir.compile("Total of Acme's orders with VAT", tools=[fetch_orders, add_vat], path=path)
        print("compiled:", path.name, path.stat().st_size, "bytes")

        # No provider needed from here on. The file names the tools it uses,
        # and only those are passed to the plan.
        for _ in range(3):
            result = await SIR.run_compiled(path, [fetch_orders, add_vat])
            print("total with VAT:", result.final_result, "| LLM calls:", result.usage.llm_calls)
        assert result.final_result == 299.51


asyncio.run(main())
