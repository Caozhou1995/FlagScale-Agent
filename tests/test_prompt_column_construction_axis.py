"""Pin (b2)'s construction half: a column's boundary is not the whole column.

Field evidence: an agent corrected the offset of its annealing window (p[13:]
-> p[15:]), got an in-bound number, and reported all constraints passing. The
contract derived the same Tm from a longer string built by extending a shared
suffix, and the true difference was over the bound. A right offset under the
wrong construction reads green and still fails, so the provenance datum must
fix the construction as well as the boundary.

Pinned verbatim: it is content-bearing prose, and a topical "contains the word
axis" assertion would pass on any rewording that lost the action.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as PROMPT

FLAT = re.sub(r"\s+", " ", PROMPT)


def test_construction_is_named_alongside_the_boundary():
    low = FLAT.lower()
    # 2026-12-10: boundary and construction are named in one clause, so that a
    # compressed rewrite cannot keep the boundary and silently drop the
    # construction half.
    assert "each column's boundary and its construction must be fixed by a datum you read" in low


def test_names_the_specific_failure_mode():
    # The exact shape observed: the offset was corrected, the construction was not.
    # 2026-12-09: the vivid form of this clause was folded into the sentence that
    # states the requirement itself (a checker sharing your generator certifies
    # your own construction); pin that sentence instead.
    assert "not one sharing your generator" in FLAT


def test_clause_stays_task_agnostic():
    """No benchmark vocabulary: the clause is a general rule, not this task's."""
    banned = [
        "dna", "bsai", "ggtctc", "primer", "overhang", "anneal",
        "oligotm", "primer3", "plasmid", "egfp", "clamp", "fasta",
        "terminal-bench", "dna-assembly",
    ]
    low = FLAT.lower()
    for word in banned:
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), (
            f"clause leaked task vocabulary: {word}"
        )
