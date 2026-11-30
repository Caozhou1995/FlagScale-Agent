"""Pin E8's definition of what does NOT refute a slot.

Measured failure this pins (trial LAAajRG, prompt 30db7aa2): the agent DID
list the 5-prime flanking axis as sub-requirement (c) — the previous clause
worked — then closed it with

    "NEB's Golden Gate primers always start with GGTCTC at the 5' end, and
     this works. I'm confident; standard practice."

and shipped 8/8 primers with the site at index 0. E8 already said
"unrefuted ... KEEP it", but left "unrefuted" undefined, so convention read
as a refutation. The clause now names what refutes: a quoted rule or an
observed byte.

The assertion is on the delivered prompt bytes, and its ORDER matters: the
refutation standard must appear inside the same clause that says KEEP it,
not somewhere else in the document.
"""
import re
from pathlib import Path

PROMPT = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"


def _body() -> str:
    src = PROMPT.read_text()
    m = re.search(r'SYSTEM_PROMPT_STATIC\s*=\s*"""([\s\S]*?)"""\s*\n', src)
    assert m, "SYSTEM_PROMPT_STATIC not found"
    return m.group(1)


def test_unrefuted_is_defined_by_quoted_rule_or_observed_byte():
    body = _body()
    assert "only a quoted rule or an observed byte refutes" in body


def test_convention_confidence_and_recall_are_not_refutations():
    body = _body()
    # all three non-bases must stay named, or the clause narrows again
    assert re.search(
        r"never convention, confidence or recall", body
    ), "the three non-bases (convention / confidence / recall) must all stay named"


def test_refutation_standard_sits_inside_the_keep_clause_in_order():
    """Order, not distance: the definition must precede 'KEEP it' in the same clause."""
    body = _body()
    i_def = body.find("only a quoted rule or an observed byte refutes")
    i_keep = body.find("or harmless, KEEP it")
    assert i_def != -1 and i_keep != -1
    assert i_def < i_keep, "the refutation standard must come BEFORE the KEEP decision"
    # and they must be close enough to be one clause, not two far-apart sentences
    between = body[i_def:i_keep]
    assert len(between) < 200, f"definition and KEEP are {len(between)} chars apart — not one clause"
