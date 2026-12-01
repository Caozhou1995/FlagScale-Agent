"""A guessed consumer must not veto what the authority requires.

Measured 2026-12-01 (dna-assembly, both trials of the 17:04 batch): each agent
correctly applied E9 to a 5' clamp element, then overrode it with an imagined
parser ("a grader doing primer.startswith('GGTCTC') would fail"), shipped
primers with zero clamp, and the real grader failed on
    assert i >= 1, "Primer must have clamp of at least 1 nucleotide before BsaI site."
Both runs scored 0 for exactly that one element while every other clause passed.

The governing rule already existed but sat in the close-out section (87% of the
prompt), long after the build-time decision it had to govern. This locks the
build-time placement: the E9 block itself must name the guessed consumer.
"""

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as PROMPT


def _e9_segment() -> str:
    start = PROMPT.find("E9 AN UNREAD STANDARD")
    assert start != -1, "E9 block must exist"
    end = PROMPT.find("E10 A SELF-AUTHORED")
    assert end > start, "E10 must follow E9"
    return PROMPT[start:end]


def test_guessed_consumer_named_inside_e9():
    """The prohibition must live where the standard-vs-shape competition is decided."""
    seg = _e9_segment()
    assert "GUESSED CONSUMER" in seg, (
        "E9 must name the guessed consumer by that name, at the point where an "
        "authority requirement competes with an unstated shape"
    )


def test_guessed_parser_never_vetoes():
    """It must be executable: name the actor (a parser/grader shape) and the verdict."""
    seg = _e9_segment()
    assert "imagined parser" in seg, "must name the imagined parser as the actor"
    assert "never vetoes an element" in seg, "must state the verdict, not a preference"


def test_close_out_clause_still_present():
    """Moving/duplicating does not license deleting the close-out sentence."""
    assert "never a guess at what an unseen scorer prefers" in PROMPT
