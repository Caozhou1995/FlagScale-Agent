"""The criterion for choosing between readings is TRUTH, not COVERAGE.

Measured 2026-12-03 (dna-assembly, 3 runs): the agent computed a value under
several spans, saw every reading clear the stated bound, and shipped — without
ever asking WHICH span the field's own mechanism makes true (an overhang that
does not pair with the template is not part of the annealing tract, so it does
not enter the Tm). "Both readings pass" had become the criterion; the
mechanism question was never asked.

This test locks the ruling: coverage (satisfy both) is a FALLBACK for rivals no
mechanism ranks, never the criterion. It asserts (a) the rule exists in the
static prompt, (b) it names the field's mechanism as the judge, (c) the
coverage fallback is explicitly demoted, and (d) the prior/posterior guard
injection carries the same ranking so the two channels cannot drift.
"""
import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC
from flagscale_agent.react.guard import prior_posterior

FLAT = re.sub(r"\s+", " ", SYSTEM_PROMPT_STATIC)


def test_the_truth_criterion_exists_at_the_conflict_site():
    assert "the criterion is TRUTH, not coverage" in FLAT


def test_it_names_the_field_mechanism_as_the_judge():
    seg = FLAT.split("the criterion is TRUTH, not coverage", 1)[1][:400]
    assert "what physically pairs" in seg
    assert "what the named term covers" in seg
    assert "what the tool does when run" in seg


def test_everyday_sense_and_easier_rival_are_both_refused():
    seg = FLAT.split("the criterion is TRUTH, not coverage", 1)[1][:400]
    assert "never the word's everyday sense" in seg
    assert "never the one easier to satisfy beside its rival" in seg


def test_coverage_is_demoted_to_a_fallback_not_the_criterion():
    seg = FLAT.split("when none dominates, cover the top-2", 1)[1][:400]
    assert "coverage FALLING BACK, never the criterion" in seg
    assert "ship the reading the FIELD's mechanism makes TRUE" in seg


def test_the_guard_injection_carries_the_same_ranking():
    """Same ruling must reach the cadenced channel, or the two drift apart."""
    inj = re.sub(r"\s+", " ", prior_posterior.PriorPosteriorGuard()._text(5))
    assert "OWN MECHANISM makes true" in inj
    assert "coverage (satisfy both) is only for rivals no mechanism ranks" in inj
