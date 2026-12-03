"""Pins WHERE the PRIOR / POSTERIOR rule is delivered, and where it is NOT.

History: the rule used to live in two TimeBudget rungs (25% "PRIOR AUDIT" and
50% "PRIOR AUDIT RE-CHECK"). Measured on the dna-assembly line, that delivery
had 0/2 uptake — both trials received it before writing the deliverable and
neither acted on it, because a rung arrives once, inside a six-bullet block,
minutes away from the decision it is meant to govern.

The rule now lives in PriorPosteriorGuard, injected every 5 executed non-meta
tool calls, so it appears AT the decisions. These assertions pin that move in
both directions: the guard must carry the rule, and the TimeBudget rungs must
NOT carry it any more (a leftover copy would be the "重复插入" duplicate the
guard's cadence already makes unnecessary).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flagscale_agent.react.guard.prior_posterior import PriorPosteriorGuard
from flagscale_agent.react.guard.time_budget import TimeBudgetGuard


def _render(thr):
    return TimeBudgetGuard(lambda: None)._message(
        thr, {"elapsed": 300.0, "remaining": 900.0, "pct": float(thr)}
    )


def test_guard_carries_the_rule_and_both_resolution_paths():
    msg = PriorPosteriorGuard()._text(5)
    # names what a prior IS, so the agent can enumerate its own
    assert "you did not read this session" in msg
    # and both resolution paths
    assert "gets one evidence attempt NOW" in msg
    assert "STRICTEST reading it could demand" in msg


def test_guard_ranks_thinking_search_as_a_prior_not_a_posterior():
    """The whole point of the split: re-reading your own reasoning is not
    evidence about the world. It must sit on the PRIOR side."""
    msg = PriorPosteriorGuard()._text(5)
    prior_col, posterior_col = msg.split("POSTERIOR (the only thing")
    assert "thinking_search" in prior_col
    assert "recall_search" in prior_col
    assert "thinking_search" not in posterior_col
    assert "recall_search" not in posterior_col
    assert "EXPERIMENT RESULT" in posterior_col
    assert "EXTERNAL AUTHORITY" in posterior_col


def test_time_budget_rungs_no_longer_duplicate_the_rule():
    """Moved, not copied: the rungs keep pacing and skeleton advice only."""
    for thr in (25, 50):
        msg = _render(thr)
        assert "PRIOR AUDIT" not in msg, f"duplicate rule re-appeared at {thr}%"
        assert "you did NOT read this session" not in msg


def test_pacing_and_skeleton_advice_survive_the_removal():
    """The pre-existing TimeBudget content must be untouched by the move —
    the same positive bound the removal tests need beside them."""
    assert "front-load the expensive steps" in _render(25)
    assert "SKELETON BOUNDS THE SHAPE, NOT THE REQUIREMENTS" in _render(50)
    assert "re-check before" not in _render(50).lower()
