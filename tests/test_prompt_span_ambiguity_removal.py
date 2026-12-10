"""Pin §3(b)'s "remove the span ambiguity" half.

The diagnosis half of this clause ("the span the consumer measures is the
MATCHED region") is pinned in test_prompt_measured_span_clause.py. It named
the mechanism but left the agent with nothing to DO about it: the remedy it
offered was "compute on the consumer's span", which requires knowing the
consumer's matching rule — unavailable in the very cases that matter.

This half makes it executable WITHOUT that knowledge, by attacking the
ambiguity at design time: choose the free parameter so the two readings
collapse, or measure both and require every reading to clear the bound.

Pinned verbatim: it is content-bearing prose, and a topical "contains the
word span" assertion would pass on any rewording that lost the action.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as PROMPT

FLAT = re.sub(r"\s+", " ", PROMPT)


def test_states_the_design_time_preference():
    # The ruling: removing the ambiguity beats satisfying it.
    assert "cheaper to remove than to satisfy" in FLAT


def test_names_the_parameter_and_the_collapse():
    # 2026-12-10: the collapse escape was removed — a boundary the solver picks so
    # that only one reading survives is the solver settling the span, not the material.
    assert "where the material leaves it open, never settle on the convenient end" in FLAT
    assert "the readings collapse" not in FLAT


def test_names_the_unsatisfiable_case_fallback():
    # No span clears all: cover both readings, and never move the choice to fit the
    # bound (that fallback licensed picking the convenient end).
    assert "failed bound moves the choice" not in FLAT
    assert "compute under BOTH spans" in FLAT
    assert "not the one you meant" in FLAT


def test_requires_a_test_of_the_collapse():
    # A claim of collapse that was never exercised is the failure mode.
    assert "Disagreement on a real instance means another parameter controls it" in FLAT
    assert "another parameter controls it" in FLAT


def test_extends_the_measured_span_clause_it_depends_on():
    """It must follow the diagnosis it operationalises, in the same paragraph."""
    i = FLAT.find("Compute it on that matched span")
    j = FLAT.find("Span ambiguity is cheaper to remove than to satisfy")
    assert i != -1 and j != -1
    # 2026-12-09: the clause gained its TERMINAL branch (what to do when no span
    # clears all bounds), which sits between the two anchors; widen the window so
    # the assertion still checks ATTACHMENT (same paragraph) not raw distance.
    assert 0 < j - i < 700, "must attach to the span clause, not float elsewhere"


def test_clause_stays_task_agnostic():
    """No benchmark vocabulary: the clause is a general rule, not this task's."""
    banned = [
        "dna", "bsai", "ggtctc", "primer", "overhang", "anneal",
        "oligotm", "primer3", "plasmid", "egfp", "clamp", "fasta",
        "terminal-bench", "dna-assembly",
    ]
    low = FLAT.lower()
    for word in banned:
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), (
            f"clause leaked task vocabulary: {word}"
        )
