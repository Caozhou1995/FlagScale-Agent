"""KnowledgeSkillGuard: an exhausted route set must not park a required element.

Measured failure this file locks in (4-trial DNA batch, 2 of 4 trials fell in
exactly this shape): the agent read the authoritative rule, tried to confirm it
(vendor page -> HTTP 403, alternate host, archive snapshot, all failed), wrote
the requirement down as a TODO ("[need to check]") and then generated its
artifact from a template that had no slot for the element at all.

The advisory's MISSING branch used to offer only one move -- "fetch AGAIN with a
narrower query, a different source, or a mirror" -- which has no exit once the
route set is exhausted, so parking the element was the only consistent reading.
The rule now has to state the terminal move: build the strictest reading of the
named authority into the artifact, and let the note record provenance for a
DELIVERED element rather than substitute for one.

The predicates below are exercised on the real advisory text AND on the old
wording, so a revert turns them red instead of passing by construction.
"""

from __future__ import annotations

from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.guard.knowledge_skill import KnowledgeSkillGuard

# A page arrived: the guard takes the info-gain (three-state) branch.
ACQUIRED_RESULT = (
    "Enzyme handbook, section 3: at least one base should be present on the "
    "5' side of the recognition site."
)
# Nothing arrived: the guard takes the switch-source branch.
FAILED_RESULT = "[WEB_FETCH_HTTP_403] origin returned 403 Forbidden"


def _post(result: str) -> str:
    guard = KnowledgeSkillGuard()
    ctx = GuardContext(
        tool_name="web_fetch",
        tool_args={"url": "https://example.invalid/spec"},
        tool_result=result,
    )
    verdict = guard.check_post(ctx)
    assert verdict is not None, "web_fetch must trigger the info-gain advisory"
    assert verdict.action == "inject"
    return verdict.message


def _missing_bullet(message: str) -> str:
    """The MISSING state's own text, cut at the next state."""
    start = message.index("MISSING")
    end = message.index("SELF-FILLABLE")
    assert start < end, "MISSING must precede SELF-FILLABLE in the three-state list"
    return message[start:end]


def _bullet_has_terminal_move(bullet: str) -> bool:
    """True iff the MISSING branch says what to do when no route answers.

    Requires all three: the route set is called finite, the strictest reading is
    built into the artifact, and the delivery note is explicitly NOT a stand-in
    for the element. A retry-only ending fails.
    """
    text = " ".join(bullet.split())
    needs = ("FINITE", "STRICTEST", "BUILD", "never stand in for one")
    return all(n in text for n in needs) and not text.endswith("a mirror.")


def test_missing_branch_states_the_terminal_move() -> None:
    message = _post(ACQUIRED_RESULT)
    bullet = _missing_bullet(message)
    assert _bullet_has_terminal_move(bullet), bullet
    # The parked-requirement wording is named as the drop it is.
    assert "Still need to check" in " ".join(bullet.split())


def test_failed_fetch_branch_states_the_terminal_move() -> None:
    message = _post(FAILED_RESULT)
    flat = " ".join(message.split())
    assert "(4) IF NO ROUTE ANSWERS" in flat
    assert "route set is FINITE" in flat
    assert "BUILD it into the artifact" in flat
    # (4) must come after the three acquisition routes, not replace one.
    assert flat.index("(4) IF NO ROUTE ANSWERS") > flat.index("(3) OFFLINE SOURCE")


def test_terminal_move_predicate_rejects_the_old_retry_only_wording() -> None:
    """The predicate must be able to go RED on the wording that caused the drop."""
    old = (
        "  • MISSING — the gap is still open and it is NOT self-fillable "
        "(needs an external fact you don't have). Do NOT reason from memory — "
        "fetch AGAIN with a narrower query, a different source, or a mirror.\n"
        "  • SELF-FILLABLE — the fetch gave you enough that the remaining gap "
        "can be closed by REASONING.\n"
    )
    bullet = _missing_bullet(old)
    assert not _bullet_has_terminal_move(bullet), (
        "old retry-only wording must fail the terminal-move predicate"
    )
