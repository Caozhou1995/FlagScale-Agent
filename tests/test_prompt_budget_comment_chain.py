"""The budget comment chain must agree with the constant, or the raise is a typo.

BUG3 of the 2026-11-29 review was not a wrong number: `PROMPT_BUDGET` was
52_200 while the recorded chain stopped at 51500. The chain's own last line
says why that is fatal -- "an unrecorded raise and a typo are indistinguishable
once the number lives alone on one line". Nothing checked it, so the two drifted
apart silently, exactly the way a severed sentence drifted past every budget and
presence assertion in the same review.

Two shapes are checked, both on the file's real bytes:

  1. the chain is MONOTONIC: every `X -> Y` records a raise, so Y must be
     strictly greater than X. A downward step means an entry was edited or
     pasted into the wrong place.
  2. the chain's LAST destination equals `PROMPT_BUDGET`. A raise not recorded
     is an unrecorded raise; a constant not reached by the chain is a typo.

Each assertion is ablated at the bottom, so a green here is a reading.
"""
from __future__ import annotations

import re
from pathlib import Path

from flagscale_agent.react import prompt as P

#: A CHAIN ENTRY is a comment line that OPENS with the raise: `#: 51500 -> 51700`.
#: Anchoring on line start matters: the block also cross-references an older
#: raise mid-sentence ("would repeat the 45000->50000 mistake"), and a scan that
#: took the file's last arrow would read that as the newest entry.
_ARROW = re.compile(r"^#:\s*(\d[\d_]*)\s*->\s*(\d[\d_]*)", re.M)

SOURCE = Path(P.__file__).read_text(encoding="utf-8")


def _chain(text: str) -> list[tuple[int, int]]:
    return [(int(a.replace("_", "")), int(b.replace("_", "")))
            for a, b in _ARROW.findall(text)]


def test_chain_is_monotonic() -> None:
    steps = _chain(SOURCE)
    assert steps, "no 'X -> Y' budget raises recorded at all"
    for lo, hi in steps:
        assert hi > lo, f"budget chain step {lo} -> {hi} does not raise the budget"


def test_chain_ends_at_the_live_budget() -> None:
    steps = _chain(SOURCE)
    assert steps, "no 'X -> Y' budget raises recorded at all"
    last_to = steps[-1][1]
    assert last_to == P.PROMPT_BUDGET, (
        f"comment chain ends at {last_to} but PROMPT_BUDGET is {P.PROMPT_BUDGET}: "
        "either the raise is unrecorded or the constant is a typo")


# ── ablation: both predicates must go RED on the BUG3 shape ──────────────────

def test_ablation_monotonic_detects_a_downward_step() -> None:
    assert _chain("#: 51500 -> 51700\n#: 51700 -> 51000")[-1] == (51700, 51000)
    lo, hi = _chain("#: 51700 -> 51000")[-1]
    assert not hi > lo


def test_ablation_last_destination_detects_the_reviewed_drift() -> None:
    """The exact shape: chain stops at 51500, constant says 52200."""
    drifted = "#: 50000 -> 51000\n#: 51000 -> 51500"
    assert _chain(drifted)[-1][1] == 51500 != 52200
    agree = "#: 50000 -> 51000\n#: 51000 -> 52200"
    assert _chain(agree)[-1][1] == 52200


def test_ablation_chain_scan_ignores_a_midsentence_backreference() -> None:
    """The near-miss this lint itself hit: a block citing an OLD raise in prose
    ("would repeat the 45000->50000 mistake") must not be read as the newest
    entry. Only a line that OPENS with the raise counts."""
    text = ("#: 50000 -> 51000 on 2026-11-26\n"
            "#: 51000 -> 52000 (2026-11-28)\n"
            "#: shaving a rule would repeat the 45000->50000 mistake above\n")
    assert _chain(text) == [(50000, 51000), (51000, 52000)]
