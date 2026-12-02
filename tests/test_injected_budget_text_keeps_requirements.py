"""Injected budget/wrap-up text must not license dropping an identified requirement.

The SKELETON / crude-but-complete / smaller-scope advice is injected at 25/50/75/80/90/100%
and at plan creation. Read literally, a bare "no new analysis" or "smaller scope" line
authorizes shipping a weaker form than the requirements the agent already identified — a
named authority's recommended form is then demoted to optional. Each carrier must therefore
(i) scope "crude" to polish, and (ii) exempt a single executed read of a named authority
from whatever analysis it defers.

These assertions quote the carriers' own wording; they fail if a carrier ever regresses to
the unscoped phrasing.
"""
import re

import pytest

from flagscale_agent.react.guard import first_e2e_run, plan, plan_update, time_budget


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def _messages():
    """Every injected carrier this test covers, as (label, text)."""
    out = []
    g = time_budget.TimeBudgetGuard.__new__(time_budget.TimeBudgetGuard)
    stats = {"elapsed": 600.0, "remaining": 600.0, "pct": 50.0}
    for thr in (25, 50, 75, 80, 90, 100):
        stats["pct"] = float(min(thr, 100))
        out.append((f"time_budget:{thr}", _flat(g._message(thr, stats))))
    out.append(("plan:write_file", _flat(plan._WRITE_FILE_NO_PLAN)))
    out.append(("first_e2e:25", _flat(first_e2e_run._MSG_25)))
    src = ""
    try:
        import inspect

        src = _flat(inspect.getsource(plan_update))
    except Exception:  # pragma: no cover - source always available here
        pass
    out.append(("plan_update:source", src))
    return out


def test_every_crude_carrier_scopes_crude_to_polish():
    """A carrier that says 'crude' must also say it bounds polish, not requirements."""
    hits = []
    for label, text in _messages():
        low = text.lower()
        if "crude" not in low:
            continue
        scoped = (
            "never a weaker requirement" in low
            or "never in requirements" in low
            or "crude in polish" in low
            or "crude in polish only" in low
        )
        if not scoped:
            hits.append(label)
    assert not hits, f"unscoped 'crude' carriers: {hits}"


def test_skeleton_step_exempts_one_named_authority_read():
    """'no new analysis' must NOT cover a single read of a named authority."""
    flat = _flat(time_budget.TimeBudgetGuard.__new__(time_budget.TimeBudgetGuard)._message(
        50, {"elapsed": 600.0, "remaining": 600.0, "pct": 50.0}))
    assert "no new analysis" in flat, "the 50% skeleton step wording changed; re-anchor"
    assert "named authority" in flat, (
        "the 50% skeleton step defers analysis without exempting a named-authority read"
    )
    # the exemption must be about reading it once, not open-ended exploration
    assert "once" in flat.lower()
    assert "not the 'new analysis' this step defers" in flat.lower()


def test_90_and_wrapup_carriers_scope_crude():
    g = time_budget.TimeBudgetGuard.__new__(time_budget.TimeBudgetGuard)
    for thr in (80, 90, 100):
        flat = _flat(g._message(thr, {"elapsed": 600.0, "remaining": 60.0, "pct": float(thr)}))
        assert "crude" in flat.lower(), f"{thr}% lost its crude wording"
        assert (
            "never a weaker requirement" in flat.lower()
            or "crude' means less polish" in flat.lower()
        ), f"{thr}% 'crude' is unscoped"


def test_smaller_scope_carrier_keeps_requirements():
    g = time_budget.TimeBudgetGuard.__new__(time_budget.TimeBudgetGuard)
    flat = _flat(g._message(75, {"elapsed": 900.0, "remaining": 300.0, "pct": 75.0}))
    assert "smaller-scope" in flat.lower() or "smaller scope" in flat.lower()
    assert "never a weaker requirement" in flat.lower(), (
        "75% 'smaller scope' does not say it bounds polish, not requirements"
    )
    assert "named authority" in flat.lower()
