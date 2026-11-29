"""A section title is a promise; the paragraphs under it must keep that promise.

The 2026-11-29 review found §8 "THE LOOP ON MEMORY" carrying 1.8k chars of
fan-out doctrine (spawn_worker / dispatch_many / WHEN TO FAN OUT), §3 carrying
the memory-accumulation rule, §9 carrying the measurement rule about bounds,
and §10 carrying the stop rule that belongs to the clock. Nothing failed: no
check asked "does this paragraph belong to the section that contains it?"

WHY THIS IS OWNERSHIP AND NOT VOCABULARY. The first attempt at this lint gave
each section a bag of words and demanded that every paragraph share one. It was
unusable in both directions: on the real prompt it raised 7 false positives
(§1's S2, §2's E3, §6's DOWN/UP — all paragraphs in exactly the right place,
none sharing a word with a keyword bag), and its own ablation stayed green when
the fan-out paragraph was inserted back (the generic word "work" matched). A
predicate that is either always-red or always-green measures nothing. Verified
on the real bytes, a wide keyword list and a narrow one only move the failure
between those two states.

So the question is asked at the granularity where it is truly decidable: a
MECHANISM NAME (a tool, an operator, a name this prompt itself coins to head a
rule) has exactly one owning section by construction. A paragraph that carries
it anywhere else is filed under a title that does not promise it. Where the
name is generic enough to be legitimately cited elsewhere -- "deliverable",
"clause", "the marker", the plan tools -- ownership does not hold and the pair
is deliberately absent from the table; those are asserted by the section-order
and presence checks instead, not here.
"""
from __future__ import annotations

import re

from flagscale_agent.react import prompt as P

#: name -> the one section that owns it. Every entry is a mechanism name or a
#: rule heading coined by this prompt; a legitimately cross-section CITED name
#: ("clause", "deliverable", "the marker", plan_create/plan_update) is NOT here
#: -- see the module docstring. Verified against the live prompt: each name
#: occurs at least once, and only inside its owner.
OWNERSHIP = {
    # fan-out doctrine: wall-clock economics, i.e. §7 THE LOOP UNDER A CLOCK
    "spawn_worker": "7",
    "dispatch_many": "7",
    "TOTAL WALL-CLOCK": "7",
    "PARALLEL WORK": "7",
    "WHEN A TIME LIMIT": "7",          # the stop rule lives with the clock
    # memory doctrine
    "memory_list": "8",
    "memory_read": "8",
    "memory_write": "8",
    "recall_search": "8",
    "thinking_search": "8",
    "ACCUMULATION IS A MEMORY CLAIM": "8",
    "worst-case size": "8",            # bound-or-stream, a memory claim
    # measurement doctrine
    "A READING ON THE WRONG SIDE": "3",
    # end-of-run response contract
    "[TASK_COMPLETE]": "10",
}

_HEADING = re.compile(r"^═+ (\d+)\. .+ ═+$", re.M)


def _section_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, number) for every numbered ═ section body."""
    marks = list(_HEADING.finditer(text))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.end(), end, m.group(1)))
    return out


def _sections_of(text: str, needle: str) -> list[str]:
    """Which section numbers contain `needle` (0 = before the first heading)."""
    spans = _section_spans(text)
    hits = []
    for m in re.finditer(re.escape(needle), text):
        owner = "0"
        for start, end, num in spans:
            if start <= m.start() < end:
                owner = num
                break
        hits.append(owner)
    return hits


def _misplaced(text: str) -> list[str]:
    """Every (name, owner, found-in) that breaks the ownership table."""
    out = []
    for name, owner in OWNERSHIP.items():
        where = _sections_of(text, name)
        if not where:
            out.append(f"{name!r} is gone: its owning section §{owner} no longer "
                       f"states it, so the section's title promises a rule it "
                       f"does not deliver")
            continue
        stray = sorted({w for w in where if w != owner})
        if stray:
            out.append(f"{name!r} is owned by §{owner} but also appears in "
                       f"§{', §'.join(stray)} -- the paragraph carrying it is "
                       f"filed under a title that does not promise it")
    return out


def test_no_mechanism_is_filed_under_a_section_that_does_not_own_it() -> None:
    offenders = _misplaced(P.SYSTEM_PROMPT_STATIC)
    assert not offenders, (
        "a mechanism name lives outside the section that owns it, so a section "
        "title promises something its paragraphs do not deliver -- move the "
        "paragraph back, or change the title:\n  " + "\n  ".join(offenders))


def test_ownership_table_is_not_empty_and_every_name_exists() -> None:
    """Guard against the table silently degrading to nothing."""
    assert len(OWNERSHIP) >= 10
    for name in OWNERSHIP:
        assert _sections_of(P.SYSTEM_PROMPT_STATIC, name), (
            f"{name!r} is not in the prompt at all, so the ownership table has "
            f"rotted: it is asserting about text that no longer exists")


# ── ablation: the predicate must fire on the exact shape this review found ────

def test_ablation_detects_fan_out_filed_under_memory() -> None:
    """The real 2026-11-29 shape: spawn_worker doctrine inside a memory section."""
    drifted = (
        "════ 7. THE LOOP UNDER A CLOCK ════\n\n"
        "PARALLEL WORK: spawn_worker fans an independent part into a fresh "
        "context; the justification is TOTAL WALL-CLOCK.\n\n"
        "════ 8. THE LOOP ON MEMORY ════\n\n"
        "MEMORY pays in both directions.\n\n"
        # the regression: fan-out doctrine back inside the memory section
        "Parallel work has two layers. Across agents, spawn_worker and "
        "dispatch_many fan an independent part into a fresh context.\n\n"
        "════ 9. THE LOOP ON A PLAN ════\n\n"
        "A plan records the problem structure.\n\n"
        "════ 10. THE LOOP AT CLOSE-OUT ════\n\n"
        "Marker: [TASK_COMPLETE].\n"
    )
    found = _misplaced(drifted)
    assert any("spawn_worker" in f and "§8" in f for f in found), (
        f"predicate did not fire on the gross misplacement it exists for: {found}")


def test_ablation_goes_red_when_a_rule_silently_disappears() -> None:
    """Dropping the rule must also fail: a title promising nothing is a defect."""
    dropped = P.SYSTEM_PROMPT_STATIC.replace("TOTAL WALL-CLOCK", "wall clock")
    found = _misplaced(dropped)
    assert any("TOTAL WALL-CLOCK" in f and "gone" in f for f in found), found


def test_ablation_passes_when_nothing_moved() -> None:
    assert not _misplaced(P.SYSTEM_PROMPT_STATIC)
