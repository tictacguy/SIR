"""A plan of three steps: two lookups run in parallel, then their results are joined.

Run it with ``python examples/basic.py``. No model or network is needed.
"""

from __future__ import annotations

from scripted import ScriptedProvider

from sir import SIR, tool

PRICES = {"apples": 3.0, "pears": 4.5}


@tool
def price(item: str) -> float:
    """Price of one kilo of an item, in euro."""
    return PRICES[item]


@tool
def total(a: float, b: float) -> float:
    """Sum of two prices."""
    return a + b


# The plan a model would write for this prompt: s1 and s2 do not depend on
# each other and run at the same time; s3 waits for both.
plan = {
    "s": [
        {"id": "s1", "t": "price", "a": {"item": "apples"}},
        {"id": "s2", "t": "price", "a": {"item": "pears"}},
        {"id": "s3", "t": "total", "a": {"a": "$s1.result", "b": "$s2.result"}, "d": ["s1", "s2"]},
    ],
    "fs": "s3",
}

sir = SIR(provider=ScriptedProvider(plan), enable_memory=False, enable_reasoning=False)
result = sir.run("How much do a kilo of apples and a kilo of pears cost together?", tools=[price, total])

for step in result.steps:
    print(f"{step.step_id} {step.tool}{step.args} -> {step.result}")
print("answer:", result.final_result)
print(f"LLM calls: {result.usage.llm_calls}, tool calls: {result.usage.tool_calls}")
assert result.final_result == 7.5
