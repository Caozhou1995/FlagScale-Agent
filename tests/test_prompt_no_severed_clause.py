"""A severed clause in the system prompt must fail a check, not ship silently.

Two real sentences in the body were destroyed by a commit whose message said it
only retargeted tests (21ef5f8, 2026-11-26). One left the residue `wins;.` at
the end of ROUTE BY SITUATION; the other left E3 ending mid-clause with no
terminator at all. Nothing turned red: every budget, presence and no-leak
assertion still passed, because none of them looks at whether a sentence is
FINISHED.

This is the missing check. It is a shape check on the delivered bytes, not a
style preference:

  1. no `;.` / `..` residue anywhere (a clause that lost its tail and got the
     next punctuation glued on),
  2. every prose line of the static block ends on a terminator or a bracket,
     so a line that stops mid-thought is visible,
  3. no doubled word across a join (`the the`), the other shape a sloppy
     splice leaves behind.

Each of the three can go RED on a real instance (see the ablation cases), so a
green here is a reading, not a ritual.
"""
from __future__ import annotations

import re

import pytest

from flagscale_agent.react import prompt as P

#: Endings a finished prose line can legitimately carry. Headings (═…) are
#: handled separately; bullet lines may end on `)` or a word because the list
#: item continues the lead-in sentence above it, so list markers are exempt.
#: `}` is on the list because the header block ends several lines on a template
#: placeholder (`Working directory: {cwd}`) — a finished line, not a severed one.
TERMINATORS = (".", ":", "?", "!", '"', ")", "]", "}", "|", "—", "’")

#: A clause that lost its tail and got the next punctuation glued on leaves
#: exactly two dots. Three or more is a deliberate ellipsis (`keyword=...`),
#: which is legitimate prose, so it must NOT count.
_SEVERED_DOTS = re.compile(r"(?<!\.)\.\.(?!\.)")


def _body_lines() -> list[tuple[int, str]]:
    """(line number, text) for every prose line of the static block."""
    out = []
    for i, line in enumerate(P.SYSTEM_PROMPT_STATIC.split("\n"), 1):
        t = line.strip()
        if not t:
            continue
        out.append((i, t))
    return out


def test_no_severed_clause_residue() -> None:
    """`;.` and a bare `..` are the signatures of a clause that lost its tail."""
    s = P.SYSTEM_PROMPT_STATIC
    assert s.count(";.") == 0, "severed clause: ';.' in the prompt body"
    assert not _SEVERED_DOTS.search(s), "severed clause: bare '..' in the prompt body"


def test_every_prose_line_is_finished() -> None:
    """A line that stops mid-thought is a sentence the reader cannot parse.

    Exempt: section headings, and bullet lines (the dash-lead item is one
    clause of the lead-in sentence, so it may end on a bare word).
    """
    for ln, t in _body_lines():
        if t.startswith("════"):
            continue
        if t.startswith(("•", "-", "*")) or t.startswith("("):
            continue
        # numbered letters like "E3 ..." / "S1 ..." are prose, checked below
        assert t.endswith(TERMINATORS), (
            f"prompt line {ln} is not a finished sentence (ends {t[-40:]!r})")


def test_no_doubled_word_at_a_join() -> None:
    """A splice can leave the same word twice; that is a real defect, not style."""
    s = P.SYSTEM_PROMPT_STATIC
    for m in re.finditer(r"\b(\w+) \1\b", s):
        # `that that` and friends: name the offending pair so the failure is
        # actionable rather than a bare assertion.
        assert False, f"doubled word {m.group(0)!r} at offset {m.start()}"


# ── ablation: prove each assertion can go RED on a real instance ─────────────
# These run the SAME predicates against synthetic prompt text, so a green on
# the live prompt is not the only thing this file has ever exercised.

def _residue_red(text: str) -> bool:
    return text.count(";.") > 0 or bool(_SEVERED_DOTS.search(text))


def test_ablation_residue_detects_a_severed_clause() -> None:
    assert _residue_red("Two sections conflict: the more specific wins;.")
    assert not _residue_red("Two sections conflict: the more specific wins.")


def _unfinished_red(text: str) -> bool:
    for line in text.split("\n"):
        t = line.strip()
        if not t or t.startswith("════") or t.startswith(("•", "-", "*", "(")):
            continue
        if not t.endswith(TERMINATORS):
            return True
    return False


def test_ablation_unfinished_detects_the_E3_shape() -> None:
    """The exact shape 21ef5f8 left behind: a sentence with no terminator."""
    severed = ("E3 A recorded death on this same task class outranks your fresh "
               "reasoning. Consult memory for that class before your first "
               "substantive guess")
    intact = severed + "; the failure this ordering stops is re-deriving a " \
                        "conclusion a store experiment already refuted."
    assert _unfinished_red(severed)
    assert not _unfinished_red(intact)


def test_ablation_doubled_word() -> None:
    assert re.search(r"\b(\w+) \1\b", "the the prompt")
    assert not re.search(r"\b(\w+) \1\b", "the prompt")
