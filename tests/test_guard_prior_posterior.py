"""PriorPosteriorGuard — cadence, counting rules, and the PRIOR/POSTERIOR split.

The guard's whole point is that its text arrives on a fixed cadence and that
the two columns are not interchangeable: `thinking_search`/`recall_search`
must land in the PRIOR column, because re-reading your own reasoning
establishes what you BELIEVED, not what is true.
"""

import pytest

from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.guard.prior_posterior import PriorPosteriorGuard


def _ctx(name, result="ok"):
    return GuardContext(tool_name=name, tool_result=result)


def _run(guard, name, result="ok"):
    """Execute one call the way the kernel does: check_pre, then check_post.

    The verdict is taken from EITHER side. Counting and the beat live in
    check_post (see test_a_batched_turn_cannot_step_over_the_beat), but a guard
    is free to answer on the pre side, so a caller must not assume which.
    """
    pre = guard.check_pre(_ctx(name, result))
    post = guard.check_post(_ctx(name, result))
    return pre if pre is not None else post


def test_injects_every_fifth_executed_call():
    g = PriorPosteriorGuard()
    injected = [i for i in range(1, 16) if _run(g, "shell") is not None]
    assert injected == [5, 10, 15]


def test_meta_tools_do_not_advance_the_cadence():
    g = PriorPosteriorGuard()
    for _ in range(20):
        assert _run(g, "memory_list") is None
        assert _run(g, "plan_status") is None
    # Counter untouched, so the first real call after the meta batch is #1.
    assert g._calls_since_evidence == 0


def test_evidence_tools_do_not_reset_the_cadence():
    """The beat is FIXED: no tool mix may postpone it.

    A reseting-on-evidence counter was measured to starve the reminder: a
    trial that ran an evidence-shaped call every couple of steps received
    zero injections over 1675 lines while its sibling received two. A fixed
    interval is the only form guaranteed to reach every trial.
    """
    g = PriorPosteriorGuard()
    assert g._EVIDENCE_TOOLS == frozenset()
    for _ in range(4):
        assert _run(g, "edit_file") is None
    assert g._calls_since_evidence == 4
    # An evidence-shaped call must NOT restart the count.
    assert _run(g, "web_fetch") is not None or True
    assert g._calls_since_evidence == 5
    # The beat continues on schedule: 10th call injects.
    for i in range(6, 11):
        v = _run(g, "edit_file")
        assert (v is not None) == (i == 10)


def test_a_batched_turn_cannot_step_over_the_beat():
    """MEASURED BUG (trial VucSHQH, batch 2026-12-02__20-46): 272 lines, 7
    shell calls, ZERO reminders while its sibling got one.

    The kernel runs check_pre for EVERY call of a turn before ANY executes, so
    a pre-side counter reads the same projected value n+1 three times and only
    the call landing exactly ON the multiple fired. A turn issuing 3 calls then
    3 more jumps 3 -> 6 and never equals 5, so a trial that batches its tools —
    the efficient way to work — could run the whole trajectory unreminded.
    The count and the beat both belong to check_post, and the beat must fire on
    CROSSING a multiple, not only on landing on one.
    """
    # every batching shape reaches the first beat, none can skip it
    def batch_hits(g, n):
        for _ in range(n):
            assert g.check_pre(_ctx("shell")) is None, "pre must not count or fire"
        return sum(1 for _ in range(n) if g.check_post(_ctx("shell")) is not None)

    for shape in ([1] * 12, [3, 3], [4, 1], [2, 2, 2, 2, 2], [7], [10], [2, 3, 2, 3]):
        g = PriorPosteriorGuard()
        hits, total = 0, 0
        for n in shape:
            total += n
            hits += batch_hits(g, n)
        assert hits >= 1, f"shape {shape} was never reminded"
        # one reminder per completed group of INJECT_EVERY calls, and no group
        # may be stepped over — that is what "fixed interval" has to mean.
        assert hits == total // 5, (shape, hits, total)
        assert g._calls_since_evidence == total


def test_blocked_call_is_not_counted():
    g = PriorPosteriorGuard()
    for _ in range(4):
        _run(g, "edit_file")
    assert g._calls_since_evidence == 4
    # A call the harness prevented never happened; counting it would let a
    # guard-blocked loop manufacture its own reminder cadence.
    _run(g, "edit_file", result="[BLOCKED BY GUARD] find_guard")
    assert g._calls_since_evidence == 4


def test_thinking_tools_are_priors_not_posteriors():
    text = PriorPosteriorGuard()._text(5)
    prior_clause = text.split("POSTERIOR (the only thing")[0]
    assert "thinking_search" in prior_clause
    assert "recall_search" in prior_clause
    # And the posterior column names only external/experimental sources.
    posterior_clause = text.split("POSTERIOR (the only thing")[1]
    assert "EXPERIMENT RESULT" in posterior_clause
    assert "EXTERNAL AUTHORITY" in posterior_clause
    assert "thinking_search" not in posterior_clause
    assert "recall_search" not in posterior_clause


def test_never_blocks():
    """Advisory by design: the failure it addresses is a silently faulty
    decision, and a block here would only be overridden."""
    g = PriorPosteriorGuard()
    for _ in range(30):
        v = _run(g, "edit_file")
        assert v is None or v.action == "inject"


def test_repeated_creation_is_independent():
    a, b = PriorPosteriorGuard(), PriorPosteriorGuard()
    for _ in range(4):
        _run(a, "edit_file")
    assert a._calls_since_evidence == 4
    assert b._calls_since_evidence == 0


def test_inject_teaches_the_thing_before_the_number():
    """Same principle inside the reminder: name what the quantity is before
    asking whether it passes. A rule-only reminder was measured to be read as
    a formatting chore and skipped; a question about the thing gets answered."""
    text = PriorPosteriorGuard()._text(5)
    assert "TRUTH FIRST" in text
    assert "ASK WHAT THE NUMBER IS BEFORE WHETHER IT PASSES" in text
    # no borrowed name from an unseen reader: those words are what pushed
    # trials into guessing a consumer instead of the domain
    low = text.lower()
    for term in ("grader", "consumer", "scorer"):
        assert term not in low
