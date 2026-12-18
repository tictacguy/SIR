"""Federation: a parent agent delegates parts of a task to two specialised agents.

Run it with ``python examples/federation.py``. Each agent has its own
provider here; in practice they can share one, or use different models.
"""

from __future__ import annotations

from scripted import ScriptedProvider

from sir import SIR, Federation, tool


@tool
def stock(product: str) -> int:
    """Units of a product in the warehouse."""
    return {"chairs": 12, "desks": 3}[product]


@tool
def unit_price(product: str) -> float:
    """List price of a product, in euro."""
    return {"chairs": 80.0, "desks": 350.0}[product]


def agent(*plans: dict) -> SIR:
    return SIR(provider=ScriptedProvider(*plans), enable_memory=False, enable_reasoning=False)


warehouse = agent({"s": [{"id": "s1", "t": "stock", "a": {"product": "desks"}}], "fs": "s1"})
pricing = agent({"s": [{"id": "s1", "t": "unit_price", "a": {"product": "desks"}}], "fs": "s1"})

# The parent sees each child as a delegate_<name> tool and plans both calls
# in one go; they run in parallel.
parent = agent({
    "s": [
        {"id": "s1", "t": "delegate_warehouse", "a": {"task": "How many desks are in stock?"}},
        {"id": "s2", "t": "delegate_pricing", "a": {"task": "What is the list price of a desk?"}},
    ],
    "fs": "s2",
})

federation = Federation(parent, {"warehouse": (warehouse, [stock]), "pricing": (pricing, [unit_price])})
result = federation.run("How many desks do we have, and what does one cost?")

for step in result.steps:
    print(f"{step.step_id} {step.tool} -> {step.result}")
print("federated:", result.federated)
assert [s.result for s in result.steps] == ["3", "350.0"]
