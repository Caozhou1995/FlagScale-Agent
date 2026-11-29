#!/usr/bin/env python3
"""Contradiction lint for the FlagScale-Agent system prompt.

WHY THIS EXISTS
---------------
dna-assembly 3 runs (job 2026-11-29__11-45-08) all failed the same assertion
(`assert i >= 1`, the 5' clamp). All three REACHED the axis; each took a
different exit that a DIFFERENT clause of this prompt had opened:

  run1  "a validator might check ... Hard to know"  -> "recommended != required"
  run2  "Satisfied instead by the enzyme's own cut geometry"
  run3  "since BsaI needs no flanking bases"         (self-authored fact)

Root cause was not a missing clause: the prompt gave TWO opposite rulings for
ONE situation (authority unread but a requirement is visible):

  E9  'An element the unread standard MAY REQUIRE ... SHIPS'         (add it)
  S5  'A rule it MAY REQUIRE but you never read IS SATISFIED unless' (drop it)

and E9's own tail offered a third exit: 'it asks for a LABEL' -- label the
omission and ship without the element.

WHAT THIS CHECKS
----------------
(a) KNOWN-DEAD exits must be absent (each one already cost a real run).
(b) The replacement rulings must be present (deleting them silently re-opens).
(c) A generic scan for new "same situation, opposite ruling" pairs: two
    obligation sentences sharing >=3 rare topic words with opposite polarity.
    The generic scan is a SCREEN, not proof -- read every hit.

Run:  python3 tools/check_prompt_contradictions.py [--verbose]
Exit: 0 clean, 1 a dead exit returned / a ruling went missing.
"""
from __future__ import annotations

import collections
import re
import sys

sys.path.insert(0, ".")
from flagscale_agent.react.prompt import PROMPT_BUDGET, SYSTEM_PROMPT_STATIC  # noqa: E402

# --- (a) dead exits: each of these cost a run; none may come back -------------
DEAD_EXITS = [
    (r"the unread standard may require",
     "E9 softening: 'may require' downgraded a requirement to a bet"),
    (r"is satisfied unless violating",
     "S5 substitute-satisfaction: let a weaker fact discharge the requirement"),
    (r"forbids nothing \u2014 it asks for a LABEL\.\s*$",
     "E9 LABEL-only exit: label the omission, ship without the element"),
]

# --- (b) replacement rulings: deleting one silently re-opens the exit --------
REQUIRED = [
    (r"ORDER IS NOT NEGOTIABLE",
     "E9 must state the order: identified requirement beats guessed consumer shape"),
    (r"Labelling is never the alternative to shipping it",
     "E9 must forbid LABEL-as-exit"),
    (r"NEVER downgrade a stated design requirement",
     "S5 must forbid the recommended/optional downgrade by name"),
    (r"no clause cancels another",
     "S5 must keep clause independence"),
    (r"A CARRIER'S SILENCE IS NOT A NEGATIVE FINDING",
     "E8 must keep forbidding negative findings from silence"),
    (r"never your own reclassification of the authority's own word",
     "S5 must forbid re-defining what the standard 'really requires' to narrow it"),
    (r'"recommend", "should", "for efficiency"',
     "S5 must name the soft-modality words that still carry a requirement"),
]

OBLIGATION = re.compile(r"\b(must|never|always|do not|only|SHIPS|forbid\w*|required)\b", re.I)
NEGATIVE = re.compile(r"\b(never|not|no |cannot|do not|nothing)\b", re.I)


def generic_pairs(text: str) -> list[tuple[str, str, list[str]]]:
    """Screen for same-situation / opposite-ruling pairs. Read every hit."""
    sents = [x.strip() for x in re.split(r"(?<=[.;])\s+", text) if 80 < len(x.strip()) < 600]
    toks, freq = [], collections.Counter()
    for sent in sents:
        t = set(re.findall(r"[a-z][a-z\-]{4,}", sent.lower()))
        toks.append(t)
        freq.update(t)
    rare = {w for w, c in freq.items() if 2 <= c <= 8}
    obl = [i for i, x in enumerate(sents) if OBLIGATION.search(x)]
    out = []
    for a in range(len(obl)):
        for b in range(a + 1, len(obl)):
            i, j = obl[a], obl[b]
            shared = (toks[i] & toks[j]) & rare
            if len(shared) >= 3 and bool(NEGATIVE.search(sents[i])) != bool(NEGATIVE.search(sents[j])):
                out.append((sents[i], sents[j], sorted(shared)))
    return out


def main() -> int:
    verbose = "--verbose" in sys.argv
    text = SYSTEM_PROMPT_STATIC
    failures = 0

    print("== dead exits (must be ABSENT) ==")
    for pat, why in DEAD_EXITS:
        hit = re.search(pat, text, re.M)
        ok = hit is None
        print(f"  {'PASS' if ok else 'FAIL'}  {why}")
        if not ok:
            failures += 1
            print(f"        still at offset {hit.start()}: ...{text[max(0, hit.start() - 90):hit.start() + 110]!r}")

    print("== replacement rulings (must be PRESENT) ==")
    for pat, why in REQUIRED:
        ok = bool(re.search(pat, text))
        print(f"  {'PASS' if ok else 'FAIL'}  {why}")
        failures += not ok

    pairs = generic_pairs(text)
    print(f"== generic same-situation/opposite-ruling screen: {len(pairs)} hit(s) -- READ these ==")
    for i, (a, b, shared) in enumerate(pairs, 1):
        print(f"  [{i}] shared={shared[:6]}")
        if verbose:
            print(f"      A: {a[:220]}")
            print(f"      B: {b[:220]}")

    slack = PROMPT_BUDGET - len(text)
    print(f"\nslack={slack}  failures={failures}")
    if slack < 0:
        print("  FAIL  prompt exceeds PROMPT_BUDGET")
        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
