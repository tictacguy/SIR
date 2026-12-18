"""Task suite with ground-truth answers computed from the world model.

Categories, chosen to separate where plan-first and step-by-step agents differ:

* ``single``    one tool call
* ``parallel``  independent lookups, then a combination
* ``chain``     each call needs the previous result
* ``fanout``    a call returns a list, then one call per item and an aggregate
* ``adaptive``  the right next call depends on a value only known at run time
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from evals import world as w

ALL_TOOLS = ["get_office", "get_manager", "get_salary", "get_project_members",
             "get_weather", "convert_currency", "calculate"]


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    paraphrase: str
    expected: list  # every item must appear in the final answer
    tools: list = field(default_factory=lambda: list(ALL_TOOLS))


def _sal(*names):
    return sum(w.EMPLOYEES[n]["salary_eur"] for n in names)


def _city(n):
    return w.EMPLOYEES[n]["office"]


def _mgr(n):
    return w.EMPLOYEES[n]["manager"]


TASKS = [
    Task("single-1", "single", "What is the temperature in Lisbon right now, in Celsius?",
         "Tell me the current temperature in Lisbon (degrees C).", [w.WEATHER_C["Lisbon"]]),
    Task("single-2", "single", "Convert 250 USD to GBP.",
         "How much is 250 US dollars in British pounds?", [w._convert(250, "USD", "GBP")]),
    Task("parallel-1", "parallel", "What is the combined yearly salary of alice and bob, in EUR?",
         "Add up the yearly salaries of bob and alice (EUR).", [_sal("alice", "bob")]),
    Task("parallel-2", "parallel",
         "How many degrees Celsius warmer is Lisbon than Toronto right now?",
         "Give the current temperature difference, in C, between Lisbon and Toronto (Lisbon minus Toronto).",
         [w.WEATHER_C["Lisbon"] - w.WEATHER_C["Toronto"]]),
    Task("parallel-3", "parallel",
         "What is the total yearly salary of carol, erin and grace, converted to USD?",
         "Sum the EUR salaries of grace, erin and carol and express the total in US dollars.",
         [w._convert(_sal("carol", "erin", "grace"), "EUR", "USD")]),
    Task("chain-1", "chain", "What is the temperature at the office where alice works?",
         "How warm is it, in Celsius, in the city of alice's office?", [w.WEATHER_C[_city("alice")]]),
    Task("chain-2", "chain", "In which city does bob's manager work?",
         "Find the office city of the person who manages bob.", [_city(_mgr("bob"))]),
    Task("chain-3", "chain",
         "What is the yearly salary of frank's manager's manager, in GBP?",
         "Take frank, go up two levels in the management chain, and give that person's salary in pounds.",
         [w._convert(w.EMPLOYEES[_mgr(_mgr("frank"))]["salary_eur"], "EUR", "GBP")]),
    Task("fanout-1", "fanout", "What is the total yearly salary of all members of project atlas, in EUR?",
         "Add up the EUR salaries of everyone on the atlas project.", [_sal(*w.PROJECTS["atlas"])]),
    Task("fanout-2", "fanout",
         "List the office cities of all members of project borealis.",
         "Where are the offices of the people on project borealis?",
         sorted({_city(n) for n in w.PROJECTS["borealis"]})),
    Task("fanout-3", "fanout",
         "What is the average yearly salary of the members of project cygnus, in EUR?",
         "Compute the mean EUR salary across project cygnus members.",
         [round(_sal(*w.PROJECTS["cygnus"]) / len(w.PROJECTS["cygnus"]), 2)]),
    Task("adaptive-1", "adaptive",
         "Check the temperature at bob's office. If it is above 10 C, convert 100 EUR to USD, "
         "otherwise convert 100 EUR to NOK. Give the converted amount.",
         "Look up how warm it is where bob works: over 10 C means convert 100 EUR into USD, "
         "anything else means convert 100 EUR into NOK. Report the result.",
         [w._convert(100, "EUR", "USD" if w.WEATHER_C[_city("bob")] > 10 else "NOK")]),
    Task("adaptive-2", "adaptive",
         "If alice earns more than 60000 EUR, give her salary in CAD; otherwise give her manager's office city.",
         "Does alice make over 60000 EUR a year? If yes, report her salary in Canadian dollars, "
         "if not, report the city where her manager works.",
         [w._convert(_sal("alice"), "EUR", "CAD") if _sal("alice") > 60000 else _city(_mgr("alice"))]),
    Task("adaptive-3", "adaptive",
         "Find the coldest office city among the members of project cygnus. Answer with only that city and its temperature.",
         "Among the offices of project cygnus members, which city is the coldest and how cold is it?",
         [min({_city(n) for n in w.PROJECTS["cygnus"]}, key=lambda c: w.WEATHER_C[c]),
          min(w.WEATHER_C[_city(n)] for n in w.PROJECTS["cygnus"])]),
]

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def check(task: Task, answer) -> bool:
    """True when every expected value appears in the answer.

    Numbers match within 0.5% (agents may round), strings match as whole words.
    """
    text = "" if answer is None else str(answer)
    nums = _numbers(text)
    for exp in task.expected:
        if isinstance(exp, (int, float)):
            tol = max(0.01, abs(exp) * 0.005)
            if not any(abs(n - exp) <= tol for n in nums):
                return False
        elif not re.search(rf"\b{re.escape(str(exp))}\b", text, re.IGNORECASE):
            return False
    return True
