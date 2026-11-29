"""A remembered convention must never fill a dominance-test column, and the
strictest reading must never be read as the least-demanding one.

Measured context: trial YhxGGUt deleted the 5' extra-base slot after calling
"most published Golden Gate protocols omit the leader" the dominant reading,
and calling "no extra base" the strictest defensible reading. Both sentences
below close exactly that hole, so each is pinned here; deleting either one
must turn this file red.
"""
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
FLAT = " ".join(SRC.read_text(encoding="utf-8").lower().split())


def test_convention_cannot_fill_a_dominance_test_column():
    # "most published protocols do X" is exactly what convention means, and a
    # dominance test may only be decided by a SOURCED reading (E1/E2).
    assert "never fills a dominance-test column" in FLAT
    assert '"most published protocols do x" is convention, not evidence, nor dominant' in FLAT


def test_unsourced_convention_cannot_veto_the_stricter_reading():
    assert "a remembered convention is not defensible and never outranks a sourced reading" in FLAT
    assert "never grounds to veto stricter" in FLAT


def test_strictest_is_not_the_reading_that_asks_least():
    # The measured misreading: "strictest defensible reading" was taken to mean
    # "drop the slot, because that is what most protocols do".
    assert "never the reading that asks least" in FLAT


def test_thinking_slots_are_the_first_basis_and_a_stand_in_cannot_veto_one():
    assert "your thinking's slots are the first basis, none can veto one" in FLAT
    assert "hold that slot to the field or fact standard yourself" in FLAT


def test_no_benchmark_literals_leaked():
    for bad in ("clamp", "dna", "bsai", "ggtctc", "primer"):
        assert bad not in FLAT
