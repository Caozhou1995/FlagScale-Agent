"""The budget constant must agree with its own documentation.

The comment above `PROMPT_BUDGET` states the rule the constant obeys: a raised
ratchet inside a fixed envelope, pinned by an anti-decay assertion. Two things
are checked on the file's real bytes:

  1. the constant parses, and the value is the one the anti-decay test pins;
  2. the comment block immediately above it DESCRIBES that rule (ratchet,
     fixed envelope) instead of leaving the number undocumented.

Both assets exist because a bare number with no stated rule is a number nobody
can safely change, and a rule with no number is prose. Each assertion is
ablated at the bottom, so a green here is a reading.
"""
from __future__ import annotations

import re
from pathlib import Path

from flagscale_agent.react import prompt as P

SOURCE = Path(P.__file__).read_text(encoding="utf-8")

_VALUE = re.compile(r"^PROMPT_BUDGET\s*=\s*([\d_]+)\s*$", re.M)


def _constant(text: str) -> int:
    found = _VALUE.findall(text)
    assert len(found) == 1, f"expected exactly one PROMPT_BUDGET assignment, got {found}"
    return int(found[0].replace("_", ""))


def _block_above(text: str) -> str:
    lines = text.splitlines()
    idx = next(i for i, ln in enumerate(lines) if ln.startswith("PROMPT_BUDGET"))
    collected: list[str] = []
    for ln in reversed(lines[:idx]):
        if ln.startswith("#"):
            collected.append(ln)
        else:
            break
    return "\n".join(reversed(collected))


def test_constant_parses_and_matches_the_module() -> None:
    assert _constant(SOURCE) == int(P.PROMPT_BUDGET)


def test_the_block_states_the_rule_the_constant_obeys() -> None:
    block = _block_above(SOURCE).lower()
    assert block, "PROMPT_BUDGET carries no documenting comment"
    assert "ratchet" in block, "the rule (a raised ratchet) must be named"
    assert "envelope" in block or "ceiling" in block, "the fixed bound must be named"


def test_block_carries_no_change_history() -> None:
    """A comment is a functional description, not an iteration log."""
    block = _block_above(SOURCE)
    for shape in (r"\d{4}-\d{2}-\d{2}", r"->", r"REVIEW", r"BUG\d"):
        assert not re.search(shape, block), (
            f"budget comment carries history ({shape}); describe the rule instead")


def test_ablation_bare_number_is_rejected() -> None:
    bare = "PROMPT_BUDGET = 54_900\n"
    assert _block_above(bare) == ""


def test_ablation_history_shape_is_rejected() -> None:
    hist = "#: 53360 -> 53860 (2026-12-01)\nPROMPT_BUDGET = 54_900\n"
    assert re.search(r"->", _block_above(hist))


def test_ablation_rule_shape_is_accepted() -> None:
    good = "#: A raised ratchet inside a fixed envelope.\nPROMPT_BUDGET = 54_900\n"
    block = _block_above(good).lower()
    assert "ratchet" in block and "envelope" in block
