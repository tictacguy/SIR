"""`$item` inside string arguments (#48): literal, typed, never evaluated."""

from __future__ import annotations

from sir import SIR, tool
from sir.graph import resolve_refs
from sir.models import StepStatus

from tests.conftest import FakeProvider


def test_whole_value_item_keeps_its_type():
    for item in (3, 2.5, True, None, {"a": 1}, [1, 2]):
        assert resolve_refs("$item", {"$item": item}) is item


def test_item_inside_a_string_is_replaced_with_text():
    out = resolve_refs({"url": "https://example.com/$item", "n": "page $item of 3"}, {"$item": 7})
    assert out == {"url": "https://example.com/7", "n": "page 7 of 3"}


def test_item_is_replaced_in_nested_values_and_every_occurrence():
    out = resolve_refs({"q": ["$item/$item", {"k": "x-$item"}]}, {"$item": "ab"})
    assert out == {"q": ["ab/ab", {"k": "x-ab"}]}


def test_item_and_step_references_in_the_same_string():
    out = resolve_refs("$s1.result:$item", {"s1": "base", "$item": "leaf"})
    assert out == "base:leaf"


def test_longer_names_are_not_item():
    out = resolve_refs("$items $item_id $itemX $item.", {"$item": "v"})
    assert out == "$items $item_id $itemX v."


def test_item_outside_foreach_is_left_as_written():
    assert resolve_refs("https://example.com/$item", {"s1": "x"}) == "https://example.com/$item"
    assert resolve_refs("$item", {}) == "$item"


def test_inserted_text_is_not_scanned_again():
    # An item that looks like a reference, or a step result that contains
    # "$item", is copied as is: substitution happens in one pass.
    assert resolve_refs("q=$item", {"$item": "$s1.result", "s1": "secret"}) == "q=$s1.result"
    assert resolve_refs("q=$s1.result", {"s1": "a $item b", "$item": "x"}) == "q=a $item b"


def test_nothing_is_evaluated():
    for item in ("{0.__class__}", "%(x)s", "${HOME}", "`id`", "$(id)", "{{7*7}}"):
        assert resolve_refs("v=$item", {"$item": item}) == "v=" + item


async def test_foreach_passes_each_item_inside_the_string():
    seen: list[str] = []

    @tool
    def fetch(url: str) -> str:
        """Fetch a URL."""
        seen.append(url)
        return url

    p = FakeProvider({"s": [
        {"id": "s1", "t": "fetch", "a": {"url": "https://example.com/$item"}, "f": ["a", "b"]},
    ], "fs": "s1"})
    result = await SIR(provider=p, enable_memory=False, enable_optimizer=False).arun("fetch a and b", [fetch])

    assert sorted(seen) == ["https://example.com/a", "https://example.com/b"]
    assert all(s.status == StepStatus.SUCCESS for s in result.steps)
