"""The blind-spot region must TELL the agent to distrust it.

USER REQUIREMENT (2026-11-28, verbatim): "错误的盲区可比不用盲区后果更严重，
这一点一定要提醒Agent，盲区是为了多一次采样，让其对列出的点要仔细思考和筛选。"

Why this is a REQUEST ABOUT TRUST, not about the reader:
The measured failure (dna-assembly job 21-48-52, trial CQkECrH, thinking lines
842/954/1778) was the agent quoting a blind-spot line verbatim —
  "Anchor: 5' terminus of each primer ... side: at the 5' end"
— and using it to put GGTCTC at position 0 and DROP the 5' clamp. It had not
failed to think of the clamp; the region had told it the site WAS the terminus.
A listed point therefore has to be screened by the READING agent, so the demand
belongs in the text that agent receives (agent.py:_render_blindspot_region and
the in-conversation announce), not in the reader's prompt.

Two independently-testable halves:
  (A) the region says what it IS      -> "ONE extra sample, not a spec"
  (B) ... and the consequence of a bad line -> wrong > silence, DISCARD it
"""

from __future__ import annotations

from flagscale_agent.react.agent import WorkerAgent


def _region(lines=None, rounds=12):
    return WorkerAgent._render_blindspot_region(
        lines or ["PRESENCE: X | must exist | UNSET"], rounds
    )


# ── (A) it is an extra SAMPLE, not a specification ──────────────────────────


def test_region_states_it_is_one_extra_sample_not_a_spec():
    t = _region()
    assert "ONE extra sample, not a spec" in t


def test_region_keeps_the_statement_as_the_authority():
    # The subordination must not be lost while adding the distrust demand:
    # the whole point of "sample, not spec" is that the TASK TEXT outranks it.
    t = _region()
    assert "the statement itself is authoritative" in t
    assert "UNVERIFIED raw material" in t


# ── (B) a wrong line is WORSE than no line ──────────────────────────────────


def test_region_says_a_wrong_line_is_worse_than_no_line():
    t = _region()
    assert "A WRONG line is worse than no line at all" in t


def test_region_explains_WHY_it_is_worse_instead_of_merely_warning():
    # A bare "be careful" is not screenable. The failure mode is that a bad
    # line reads like a requirement, so the text must name that mechanism.
    t = _region()
    assert "reads like a confident instruction" in t
    assert "Silence would at least have left you" in t


def test_region_requires_discarding_the_lines_that_fail():
    t = _region()
    assert "SCREEN it" in t
    assert "DISCARD it and say so" in t
    assert "being listed here is not evidence" in t


def test_region_warns_the_anchor_may_be_the_readers_paraphrase():
    # The exact dna failure was an ANCHOR/SIDE claim. Screening must be told
    # to re-check that the quoted side is the one the bytes must land on.
    t = _region()
    assert "reader's paraphrase" in t
    assert "must land on" in t


def test_region_forbids_settling_merely_because_a_line_named_it():
    t = _region()
    assert "Never settle a detail a particular way merely because" in t


# ── the region still renders its payload, and the demand is not the payload ─


def test_region_still_carries_every_line_verbatim():
    # The distrust text must not swallow the content it is warning about.
    lines = ["PRESENCE: clamp | must exist | UNSET", "BOUNDARY: 5' side"]
    t = _region(lines)
    for ln in lines:
        assert f"  • {ln}" in t


def test_distrust_text_lands_before_the_lines_not_after():
    # ORDER matters: a warning placed after the payload is read as a footnote.
    t = _region()
    warn = t.index("ONE extra sample, not a spec")
    body = t.index("  • PRESENCE:")
    assert warn < body


def test_region_is_not_so_short_that_the_demand_was_dropped():
    # Cheap structural floor: the old text was 305 chars of this paragraph.
    assert len(_region()) > 900


# ── (C) the console-visible announce carries the same demand ────────────────
# The comment at _poll_blindspot_ready records the measured reason: a resident
# system-prompt region is easy to scroll past, so the announce is the line the
# model actually sees in its own stream. It must not say "here is the answer".


class _AnnounceAgent:
    _BLINDSPOT_ROUNDS = 1

    def _readers_enabled(self):
        return True

    def __init__(self, region):
        self._blindspot_thread_result = region
        self._blindspot_thread_done = True
        self._blindspot_block = ""
        self.history = []


def _announce(region="BLIND SPOTS IN THIS TASK\n  • PRESENCE: X"):
    a = _AnnounceAgent(region)
    WorkerAgent._poll_blindspot_ready(a)
    assert a.history, "announce never appended"
    return a.history[-1]["content"]


def test_announce_is_still_pinned_and_prefixed():
    assert _announce().startswith("[blind-spot reader]")


def test_announce_tells_the_agent_to_screen_and_discard():
    c = _announce()
    assert "ONE extra sample, not a spec" in c
    assert "screen each line" in c
    assert "discard" in c


def test_announce_states_that_a_wrongly_listed_point_is_worse_than_none():
    c = _announce()
    assert "worse than" in c and "no line at all" in c
