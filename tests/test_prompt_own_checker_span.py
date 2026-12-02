"""(b2)/BEFORE-YOU-SHIP: the checker and the SPAN must come from the contract.

Field evidence: a run built its own two-column table and reported every column
in bound, then failed because the contract's code measured the same quantity on
a longer span (shared-suffix extension). A checker written to the agent's own
definition shares its source with the generator, so it cannot fail.

Pinned as content-bearing prose: it names the concrete action (run the producing
artifact's own checker) and the concrete span rule (the contract fixes WHICH
SPAN), so a rewrite that drops either action turns these red.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as PROMPT

FLAT = re.sub(r"\s+", " ", PROMPT)


def _b2() -> str:
    start = FLAT.find("A REJECTED READING IS A COLUMN YOU STILL HAVE TO FILL")
    assert start != -1, "(b2) paragraph missing"
    end = FLAT.find("(c) THE LABELS.", start)
    assert end > start
    return FLAT[start:end]


def test_b2_requires_the_artifact_own_checker():
    b2 = _b2()
    assert "OWN checker" in b2, "b2 no longer requires the artifact's own checker"
    assert "not one sharing your generator" in b2, (
        "b2 lost the reason: a self-authored checker shares its source"
    )


def test_before_you_ship_names_the_span_rule():
    start = FLAT.find("BEFORE YOU SHIP")
    assert start != -1
    seg = FLAT[start:start + 2000]
    assert "WHICH SPAN" in seg, "the span dimension is not named at the ship gate"
    assert "run its own checker on the delivered bytes" in seg, (
        "the ship gate does not say to run the contract's checker on the bytes"
    )


def test_clause_stays_task_agnostic():
    banned = [
        "dna", "bsai", "ggtctc", "primer", "overhang", "anneal", "oligotm",
        "plasmid", "clamp", "fasta", "terminal-bench", "dna-assembly", "e1601",
    ]
    low = FLAT.lower()
    for word in banned:
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), word


def test_time_budget_inject_repeats_the_checker_rule():
    """Track 2 (guard inject) must restate the same rule at the decision point."""
    from flagscale_agent.react.guard import time_budget as tb

    src = tb.__doc__ or ""
    import inspect

    fsrc = inspect.getsource(tb)
    assert "PRODUCING ARTIFACT'S OWN CHECKER" in fsrc
    assert "WHICH SPAN" in fsrc
    assert "cannot fail" in fsrc
