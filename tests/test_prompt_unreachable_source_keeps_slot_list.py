"""An unreachable authority must not shrink the slot list.

Measured 2026-11-29 (trial mAFDkE3, prompt with the UNSETTLED-STATUS clause):
the agent identified the vendor's requirement, failed to fetch it (403 plus
unroutable archive), and then applied "the conservative standard form" -- a
set whose own enumeration simply did not contain one dimension. It executed
the cost-asymmetry SHAPE correctly while the LIST it applied it to had
silently narrowed to the nouns the task happened to use.

So E8 must state that an unreachable source makes the sub-requirement list
MORE necessary, and that the list comes from the artifact format itself.
"""

import re
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py").read_text()
E8 = SRC[SRC.index("E8 A CARRIER'S SILENCE"):SRC.index("E9 AN UNREAD STANDARD")]


def test_unreachable_source_makes_the_list_more_necessary():
    assert "an unreachable source makes that list MORE necessary" in E8, (
        "without this the missing authority reads as licence to shorten the list"
    )


def test_the_list_comes_from_the_format_not_the_task_nouns():
    assert "it comes from the FORMAT's own slots" in E8, (
        "the enumeration source must be the artifact format's slot set; a list "
        "rebuilt from the task's nouns silently drops a structurally present slot"
    )


def test_the_ordering_is_stated_unreachable_before_naming_the_dimension():
    """The clause is ordered: the licence to shorten must be closed BEFORE the
    omission question is asked, or the question never gets asked."""
    i_nec = E8.index("an unreachable source makes that list MORE necessary")
    i_dim = E8.index("name the dimension the list omits")
    assert i_nec < i_dim, "the no-shortening rule must precede the omission question"
