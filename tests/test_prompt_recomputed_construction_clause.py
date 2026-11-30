"""The measurement section must say that a checker may RECOMPUTE one quantity
from your bytes by a construction you did not use -- so a bound verified only
under your own construction may be checking a number nobody reads.

Guards the 2026-11-30 dna-assembly PufFHF4 failure: the agent verified its own
annealing length in 15..45 (Reading A, its chosen construction) and never
computed the grader's reconstruction (Reading B, the maximal template-matching
suffix), which came out at 46: `assert 15 <= len(extra_r) <= 45` ->
`assert 46 <= 45`.
"""
import re

from flagscale_agent.react import prompt as P

FLAT = re.sub(r"\s+", " ", P.SYSTEM_PROMPT_STATIC).strip()


def test_recomputation_by_another_construction_is_named():
    """The rule must exist and must be phrased for ANY second construction, not
    just the span case already covered by (b2)."""
    assert "may RECOMPUTE it from your bytes by another construction" in FLAT


def test_it_requires_clearing_the_bound_under_both():
    """Naming the risk is not enough: it must demand the bound hold under both."""
    assert "clear the bound under both, not just yours" in FLAT


def test_it_attaches_to_the_both_span_instruction():
    """It must sit with the instruction it qualifies, not float elsewhere."""
    i = FLAT.find("compute the quantity under BOTH spans")
    j = FLAT.find("When they disagree, treat it as a REAL defect")
    assert i != -1 and j != -1
    assert 0 < j - i < 340, "the recompute rule must follow the both-span instruction"


def test_clause_stays_task_agnostic():
    """No benchmark vocabulary -- the rule is general, not this task's instance."""
    for bad in ("ggtctc", "bsai", "primer", "clamp", "nEB", "overhang", "anneal"):
        assert bad.lower() not in FLAT[
            FLAT.index("may RECOMPUTE it from your bytes") - 300:
            FLAT.index("may RECOMPUTE it from your bytes") + 300
        ].lower()
