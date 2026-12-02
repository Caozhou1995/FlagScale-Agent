"""Pins the PRIOR AUDIT rule inside the TimeBudget guard's own injections.

The rule exists in two places on purpose: the 25% rung (before the design
locks, where an unverified prior is still cheap to fix) and the 50% rung
(re-check before the skeleton is trusted). Both are asserted separately so
either one can go red on its own.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flagscale_agent.react.guard.time_budget import TimeBudgetGuard


def _render(thr):
    return TimeBudgetGuard(lambda: None)._message(
        thr, {"elapsed": 300.0, "remaining": 900.0, "pct": float(thr)}
    )


def test_quarter_rung_lists_priors():
    msg = _render(25)
    assert "PRIOR AUDIT" in msg
    # names what a prior IS, so the agent can enumerate its own
    assert "you did NOT read this session" in msg
    # and both resolution paths
    assert "verify it now with the check that could refute it" in msg
    assert "the STRICTEST reading it could demand" in msg


def test_half_rung_rechecks_for_unverified_priors():
    msg = _render(50)
    assert "PRIOR AUDIT RE-CHECK" in msg
    assert "marked UNVERIFIED" in msg
    # an unverifiable prior must still ship the strictest reading
    assert "ship the strictest reading it could demand" in msg


def test_priors_do_not_displace_the_pacing_advice():
    """The pre-existing pacing content must survive the insertion."""
    assert "front-load the expensive steps" in _render(25)
    assert "SKELETON BOUNDS THE SHAPE, NOT THE REQUIREMENTS" in _render(50)
