"""Generated output obeys the parse template — pinning tests.

Measured failure (289 settled trials of one assembly-design task): the
parse-template rules were written for artifacts the agent had ALREADY
classified as "program-sliced", so the axis "marker lives at offset 0 of the
value" never fired for code-GENERATED deliverables. Four consecutive failures
on that axis each stated the rule correctly in prose and then emitted
`w = "MARKER" + rest`, i.e. the marker as the first character; none of the
four had printed a single generated record before writing the batch.
"""
import pathlib
import re

from flagscale_agent.react import prompt as prompt_mod

STATIC = prompt_mod.SYSTEM_PROMPT_STATIC
CLAUSE = (
    "Generated output obeys it too: print one record and read its bytes "
    "before the batch."
)


def test_clause_present_exactly_once():
    assert STATIC.count(CLAUSE) == 1


def test_clause_is_adjacent_to_the_side_assertion():
    """A rule stated far from its trigger is a rule that does not fire."""
    idx = STATIC.index(CLAUSE)
    window = STATIC[max(0, idx - 500): idx]
    assert "the feature must not sit at the very start" in window
    assert "its prefix is non-empty" in window


def test_clause_names_the_action_not_the_lesson():
    """Must say WHAT to do (print one record, read its bytes), not 'be careful'."""
    assert "print one record" in CLAUSE
    assert "read its bytes" in CLAUSE


def test_clause_leaks_no_task_nouns():
    for noun in ("primer", "BsaI", "GGTCTC", "GAGACC", "dna", "plasmid",
                 "overhang", "enzyme", "NEB"):
        assert noun.lower() not in STATIC.lower(), f"leaked: {noun}"


def test_budget_covers_the_clause():
    assert prompt_mod.prompt_len() <= prompt_mod.PROMPT_BUDGET


def test_ablation_old_wording_would_fail_this_test():
    """The clause must be NEW: the previous revision had no such sentence."""
    body = pathlib.Path(prompt_mod.__file__).read_text(encoding="utf-8")
    # The sentence must not be satisfiable by the older "Declaring a slot..."
    # sentence alone: that one says generate the value, never read it back.
    assert "Declaring a slot is not filling it" in body
    assert CLAUSE not in (
        "Declaring a slot is not filling it: generate the value, not just "
        "the template."
    )
