# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""E8 — a carrier's silence is not a negative finding.

Why this file exists (failure family measured 2026-11-20): a task can require a
property that the authoritative source the agent reads was never written to
carry (a design recommendation, a threshold, a naming convention). The agent
reads that source, does not find the property, and concludes "not required" --
so the requirement never enters its plan. The E5 copy was 4/4 in context during
that run and the agent's own reasoning still contained zero mentions of the
missing dimension: the gap is not obedience, it is a mis-read of what an
absence means.

E8 states the relation that was missing: absence in a carrier that does not
carry that dimension is not evidence, so the agent must change carrier or mark
the clause UNCONSULTED.

Every assertion here pins a RELATION of the shipped copy verbatim. Softening or
deleting the copy turns the corresponding test red -- that ablation is the only
thing that makes this file evidence rather than decoration.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC, prompt_len, PROMPT_BUDGET

# The static prompt is wrapped across source lines; normalise whitespace before
# matching so an assertion is about the SENTENCE, not the line-wrapping.
FLAT = " ".join(SYSTEM_PROMPT_STATIC.split())
LOW = FLAT.lower()


def _e8() -> str:
    """The E8 paragraph, sliced out of the shipped copy by its own markers."""
    start = FLAT.index("E8 A CARRIER'S SILENCE")
    end = FLAT.index("Each rank exists because ignoring it lost a run.")
    return FLAT[start:end]


def test_e8_exists_and_sits_at_the_evidence_ranking():
    """E8 must be an E-ranked entry, placed with the others (not a stray §5 note).

    Placement is part of the mechanism: the ranking list is what the agent reads
    when two sources disagree, which is exactly the moment this clause has to
    fire. A clause parked elsewhere is a clause read at the wrong time.
    """
    assert "E8 A CARRIER'S SILENCE IS NOT A NEGATIVE FINDING." in FLAT
    # it must come AFTER E7 and BEFORE the list's closing line
    assert FLAT.index("E7 A named authority's call") < FLAT.index("E8 A CARRIER'S")
    assert FLAT.index("E8 A CARRIER'S") < FLAT.index(
        "Each rank exists because ignoring it lost a run.")


def test_e8_names_the_dimension_relation_not_just_diligence():
    """The load-bearing relation: silence is about the CARRIER, not the NEED.

    This is the sentence whose absence let the failure happen. A rewrite that
    keeps the heading but drops the relation ("go read the source carefully")
    must redden here.
    """
    e8 = _e8()
    assert ("only if that source was written to carry X's dimension" in e8), (
        "E8 must condition the negative finding on what the carrier was written "
        "to carry -- that condition is the whole mechanism"
    )
    assert "silence is no evidence" in e8.lower()


def test_e8_gives_the_two_exits():
    """Both escapes must be named: fetch the right carrier, or mark UNCONSULTED.

    Naming only one leaves the agent with a rule it cannot follow on a carrier
    it cannot reach -- the state that produced a fabricated answer elsewhere.
    """
    e8 = _e8()
    assert "reach the carrier that holds it" in e8
    assert "keep reaching until it answers" in e8


def test_e8_forbids_the_exact_inference_that_failed():
    """The forbidden move must be stated, in the failure's own shape."""
    assert '"The source does not say X" becomes "X is not required" only if' in FLAT


def test_e8_carries_no_benchmark_literal():
    """A clause illustrated with a real task's own constants teaches nothing.

    The example IS the answer: an agent that can pattern-match the literal skips
    the reasoning the clause exists to force. Guard the abstract-only form.
    """
    e8 = _e8().lower()
    for leaked in ("clamp", "ggtctc", "bsai", "neb", "golden gate", "primer",
                   "raman", "fasttext", "sam-cell-seg", "gcode", "doom"):
        assert leaked not in e8, f"benchmark literal {leaked!r} leaked into E8"


def test_e8_does_not_swallow_the_ranking_it_lives_in():
    """Adding E8 must not delete a ranked entry (the budget's usual casualty)."""
    for head in ("E1 The task text's own named authority", "E2 The task text's own wording",
                 "E3 A recorded death", "E4 Your own constructed checker",
                 "E5 Where an authority names a variant", "E6 When a requirement is only REMEMBERED",
                 "E7 A named authority's call that errors"):
        assert head in FLAT, f"ranked entry lost while seating E8: {head!r}"


def test_e8_was_seated_without_raising_the_budget():
    """E8 came out of the fixed envelope; the ratchet was not raised to fit it.

    KEPT AS A RATCHET, NOT LOOSENED (2026-11-23). The value moved 45_000 ->
    50_000 by USER RULING ("上调预算至50000，所以不要专门腾预算"), to restore the
    §8 memory doctrine that three previous raises had each been paid out of.
    The assertion still pins an EXACT number, so a future clause must still be
    seated out of a known envelope and any further raise still needs a ruling —
    which is the property this test exists to protect.

    RULING RECORDED (2026-11-27): 50_000 -> 51_000 -> 51_500. The user stated
    "条款可以继续加。预算是可以看哪里可以压缩调整，实在不行可以增加点预算",
    and the measurement behind this raise is that the envelope had NO safe slack
    left: at 50_992 chars a scan found every remaining >=200-char sentence
    pinned by at least one test (20-char fragments present in tests/**, 0 hits
    for the 11 candidates tried), so the new clause could only be seated by
    deleting pinned prose — which the same user ruling forbids ("和现有的结合，
    不会轻易抬高prompt预算"). The raise is therefore the ruling-sanctioned path,
    not a shortcut around compression.

    RULING RECORDED (2026-11-28): 51_500 -> 52_200 for the PARSED-FORM TRIGGER
    (consumer's parse-template-first rule). The user said "加吧，再授权200预算，
    因为这种是通用问题，值得加" — the clause is task-agnostic and was licensed
    as a general fix, not a per-task patch. Cost 219 chars; laid with 87 slack.

    RULING RECORDED (2026-11-29): 52_200 -> 52_400, a REPAIR not a clause.
    Commit 21ef5f8 ("tests: retarget stale pins to the live prompt") deleted 191
    chars of live prose while claiming to touch only tests: ROUTE BY SITUATION
    lost its "equally specific..." tail and E3 lost its closing reason. Restoring
    them is not growth, so the envelope is charged and prompt.py records the
    chain. Shaving a live rule to pay for it is the 45_000 -> 50_000 mistake the
    paragraphs above say never to repeat.
    RULING RECORDED (2026-11-29): 52_400 -> 52_600, USER-AUTHORIZED +200 for a
    new clause: where a requirement's STATUS is still unsettled, decide it by
    cost asymmetry rather than by a category label. Six dna trials closed that
    state with "canonical"/"optional" (omit); the one passing trial closed it
    with "to be safe, I'll add..." (include). The user licensed the growth
    explicitly: "(c)的话可以加，给提升200预算". This is the documented exception
    to "seat a clause by compressing prose" — it rests on a USER RULING, not on
    shaving a live rule.
    """
    # RULING RECORDED (2026-11-30): 52_700 -> 52_800, USER-AUTHORIZED +100
    # ("再给你100预算完善下") to seat the E8 list-membership rule (a self-authored
    # CATEGORY never keeps a dimension the authority's text carries out of the
    # list). Same ratchet, new number.
    # RULING RECORDED (2026-11-30): 52_800 -> 53_300, USER-AUTHORIZED +200
    # ("给你抬高200预算") to seat the guessed-consumer-ranks-last clause.
    # RULING RECORDED (2026-12-01): 53_300 -> 53_360, USER-AUTHORIZED (+200 cap)
    # ("如果要抬的话，不得超过200") for the dominance-penalty-must-be-stated rule.
    # RULING RECORDED (2026-12-01): 53_360 -> 53_860, USER-AUTHORIZED +500;
    # then 53_860 -> 54_400, USER-AUTHORIZED +100 ("把缺口补上，抬高100预算")
    # ("我再给你提升500预算，要求是把网络搜索这个意识进到prompt里") to seat the
    # search-first / 403-is-not-absent route rule in the E1 paragraph.
    # RULING RECORDED (2026-12-01): 54_400 -> 54_900, same USER-AUTHORIZED +500
    # envelope ("prompt预算抬高500") for the every-admissible-span clause (section 3).
    # RULING RECORDED (2026-12-01): 55_100 -> 55_500, USER-AUTHORIZED +200
    # ("prompt可以加200预算") to seat the guessed-consumer clause at the E9
    # build-time decision point (measured: 2/2 dna runs lost exactly that element).
    # RULING RECORDED (2026-12-02): 55_500 -> 56_000, USER-AUTHORIZED +500
    # ("放在A，提升500预算") to seat the prior-vs-posterior ranking rule as the
    # FIRST sentence of E9 (measured: the same element was dropped while the
    # prose sat at the end of the section).
    assert PROMPT_BUDGET == 56_000, (
        "raising the budget needs a USER RULING (see prompt.py); a clause must be "
        "seated by compressing existing prose, not by growing the envelope"
    )
    assert prompt_len() <= PROMPT_BUDGET


def test_e8_fixes_the_enumeration_source_of_the_sub_requirement_list():
    """UNCONSULTED carries a LIST, and the list has a source.

    Measured 2026-11-29 (trial 4ieAUmA): the agent adopted E8's "strictest
    reading you can name", listed the NEB sub-requirements (a) cut geometry and
    (b) overhang rules -- and rebuilt that list from the NOUNS THE TASK USED
    ("enzyme cut-sites"), so the one dimension it had itself mentioned minutes
    earlier never entered the list. The list, not the diligence, was the gap.
    So the copy must name the enumeration source (the document's own items) and
    demand the omission question; diligence-only wording must redden here.
    """
    e8 = _e8()
    assert "from the standard's own items" in e8, (
        "E8 must fix the ENUMERATION SOURCE of the sub-requirement list -- "
        "otherwise the list is rebuilt from the task's nouns and silently narrows"
    )
    assert "never from the nouns the task used" in e8
    assert "name the dimension the list omits" in e8, (
        "the omission question is what catches a dimension the authority settled "
        "but the task text never named"
    )


def test_e8_keeps_a_slot_a_stand_in_cannot_refute():
    """A reached substitute is a CHECKER, never the contract itself.

    Measured 2026-11-29 (trials fuP8uRN / 8QYKP2w, both off 5-round readers and
    a clean /app): the agent named "NEB recommends 1-2 extra bases 5' of the
    recognition site", failed to fetch NEB, reached substitute carriers (Biopython
    REBASE geometry, a SnapGene map) and let a carrier that simply does not carry
    the 5' flanking dimension VETO a slot its own reading had produced. Both
    trials shipped site@0 and died on `assert 0 >= 1`. So E8 must make the
    agent's own construction primary and state that unrefuted + field-honest is
    enough to keep the slot; the blocking wording must redden here.
    """
    e8 = _e8()
    assert "A STAND-IN IS NOT THE CONTRACT" in e8, (
        "without this the substitute silently replaces the contract's dimension set"
    )
    assert "only CHECKS" in e8 and "none can veto one" in e8, (
        "a stand-in must be demoted to a checker that cannot delete a slot"
    )
    assert "KEEP it" in e8, (
        "unrefuted and honest under the field/fact standard must LAND the slot, "
        "not merely label its absence"
    )


def test_e8_a_category_you_author_never_keeps_a_dimension_out():
    """The LIST has a membership rule, not only an exit rule.

    Measured 2026-11-30 with ONE prompt byte string (93cf1f99) in two parallel
    trials, which split on exactly this step:
      - trial iuRvw9D listed the 5' clamp dimension and satisfied both readings
        by superset -> ctrf passed=1;
      - trial 73bCVYt wrote "the vendor-specific 'extra bases 5'' question is a
        recorded decision, not verified text" -- a CATEGORY it authored -- and
        shipped site@0 -> ctrf passed=0,
        tests/test_outputs.py:49 "assert 0 >= 1" (clamp before BsaI site).
    E8 already said what takes an element OFF the list; it did not say what keeps
    a dimension OUT of it. Without that half, a status word the agent chose does
    the same work as a quoted rule, and the sentence above never fires.
    """
    body = FLAT
    # STALE ANCHOR 2026-12-01: the enumeration was re-pointed at the label that was
    # actually used ('tool convention' in RcPVJVM) instead of the loan-word pair.
    assert "a CATEGORY you author (any name) never keeps it out" in body, (
        "E8 must state that a category the agent authors cannot keep a dimension "
        "the authority's text carries OUT of the sub-requirement list"
    )
    # The two halves must sit in one sentence, so a reader cannot satisfy the exit
    # rule while skipping the membership rule.
    i = body.index("a dimension the authority's text carries enters that list")
    j = body.index("never keeps it out")
    k = body.index("takes it off the list")
    assert i < j < k, (i, j, k)
