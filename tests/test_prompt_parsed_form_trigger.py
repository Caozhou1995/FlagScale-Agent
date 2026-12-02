"""PARSED-FORM TRIGGER clause — pinning tests.

WHY THIS CLAUSE EXISTS (evidenced, not speculative)
====================================================
Measured over 153 dna-assembly trials (2026-11-0*/dna-assembly__*, 137
settled, 21 passed = 15.3%). ONE failure cause dominated:

    85 / 137 = 62.0%  "Primer must have clamp of at least 1 nucleotide
                       before BsaI site"   (verifier: assert i >= 1)

The root cause was a STRUCTURAL TEMPLATE with a missing slot, not a missing
fact and not a failed document fetch:

  FAILING run 2026-11-28__18-07-15, line 542 wrote:
      5'-[BsaI site GGTCTC]-[1 spacer base]-[4-base overhang]-[annealing]-3'
      ^^ the site sits at the very left: the template has NO clamp slot.

  PASSING run 2026-11-28__16-25-04, line 1024 wrote:
      5'-[CLAMP][GGTCTC][spacer][OVH][A_f]-3'
      ^^ clamp is its own slot; line 1226 added the dominance argument
         'NEB: "add 4-6 bases". I'll add 4.' + 'extra clamp bases are harmless'

The "document fetch was blocked" rival is REFUTED by measurement: fetch-failure
rates were 15% (passing runs) vs 17% (failing runs), and 3 passing runs had a
failed NEB fetch too. What separated them was whether the template carried the
slot at all.

The task's own reference solution writes `ggctacggtctca$OVERHANG$ANNEAL` — a
6-nt clamp as a hard-coded literal prefix, never treated as optional.

WHY THE PRE-EXISTING PROSE DID NOT CATCH IT
===========================================
prompt.py already said "A structural formula declares which slots exist. A
position absent from the template you will generate from is absent from
everything downstream" — but with NO TRIGGER. Measured: across 146 trial logs,
evidence of the agent building a consumer-side parse template appeared in 1
(1%). The rule was present; the agent never knew when to reach for it.

This clause supplies the missing trigger: name the artifact class (a
program-sliced string with a fixed marker inside variable context) and the
required first action (write the consumer's parse template), before filling it.

Budget: the user authorized +200 for this clause alone, stating "加吧，再授权200
预算，因为这种是通用问题，值得加" (51_900 -> 52_200; cost 219, seated with 87
slack). The envelope was raised because the user ruled the clause general.
"""

from flagscale_agent.react import prompt as prompt_mod

CLAUSE = "PARSED-FORM TRIGGER:"
SLOTS = "[prefix][marker][payload][tail]"
ANCHOR = "A structural formula declares which slots exist."


def _static():
    return prompt_mod.SYSTEM_PROMPT_STATIC


class TestClauseIsPresent:
    def test_clause_exists_exactly_once(self):
        assert _static().count(CLAUSE) == 1

    def test_slot_template_is_named(self):
        """The clause is worthless without the four-segment template: the
        measured failure was a template missing a slot, so the fix must
        mandate writing the template, not 'think about structure'."""
        body = _static().split(CLAUSE, 1)[1][:400]
        assert SLOTS in body

    def test_names_the_artifact_class(self):
        body = _static().split(CLAUSE, 1)[1][:400]
        assert "program-sliced" in body
        assert "variable context" in body

    def test_demands_the_template_BEFORE_filling(self):
        body = _static().split(CLAUSE, 1)[1][:400]
        assert "FIRST" in body


class TestOrdering:
    def test_trigger_precedes_the_existing_slot_rule(self):
        """The new sentence must land immediately BEFORE the pre-existing
        'A structural formula declares which slots exist' sentence: that
        sentence is the consequence, this clause is the trigger. Placing it
        after would leave the reader with a rule and no cue to use it."""
        s = _static()
        i_new, i_anchor = s.index(CLAUSE), s.index(ANCHOR)
        assert i_new < i_anchor
        assert i_anchor - i_new < 350, (
            "trigger drifted away from the slot rule it gates")


class TestNoTaskLeak:
    def test_no_task_specific_nouns(self):
        """The clause was licensed as a GENERAL fix. Task nouns would turn it
        into a memorised answer for one benchmark and would trip the repo's
        leak gate (which scans the whole prompt.py source, comments included).
        """
        for noun in ("primer", "BsaI", "ggtctc", "NEB", "dna", "gcode",
                     "flag{", "egfp", "plasmid"):
            assert noun.lower() not in _static().lower(), (
                f"task-specific noun leaked into the prompt: {noun}")


class TestBudget:
    def test_budget_is_the_authorized_value(self):
        # 52_400 (2026-11-29): repairing prose 21ef5f8 severed, not a new
        # clause; see the raise chain in prompt.py.
        # 52_600 (2026-11-29): USER-AUTHORIZED +200 for the unsettled-status
        # cost-asymmetry clause ("(c)的话可以加，给提升200预算").
        # 52_700 (2026-11-30): USER-AUTHORIZED +100 ("给你调高100预算") for the
        # E8 exit condition (what may take a kept element off the list).
        # 53_300 (2026-11-30): USER-AUTHORIZED +200 ("给你抬高200预算") for the
        # guessed-consumer-ranks-last clause.
        # 53_360 (2026-12-01): USER-AUTHORIZED (+200 cap, "不得超过200") for the
        # dominance-penalty-must-be-stated rule.
        # 54_400 (2026-12-01): +100 USER-AUTHORIZED ("把缺口补上，抬高100预算") on top of
        # 53_860 (2026-12-01): USER-AUTHORIZED +500 ("我再给你提升500预算，要求是把网络
        # 搜索这个意识进到prompt里") for the search-first / 403-is-not-absent route rule.
        # 54_400 -> 54_900 (2026-12-01): same USER-AUTHORIZED +500 envelope
        # ("prompt预算抬高500") for the general every-admissible-span clause in section 3.
        # RULING RECORDED (2026-12-02): 55_500 -> 56_000, USER-AUTHORIZED +500
        # ("放在A，提升500预算") for the prior-vs-posterior ranking rule, seated
        # as the FIRST sentence of E9 (positional: the axis is decided there).
        assert prompt_mod.PROMPT_BUDGET == 56_000

    def test_not_over_budget(self):
        assert prompt_mod.prompt_len() <= prompt_mod.PROMPT_BUDGET

    def test_slot_declared_is_not_slot_filled(self):
        """Mirror of 'a slot absent from the template is absent downstream'.

        Measured failure (jobdir 2026-11-28__20-09-56): one clone wrote
        `[extra bases][GGTCTC][N spacer]...` (slot present) but its generator
        emitted `GGTCTC + A + TGAG + ...` with no prefix -> reward=0. A slot
        in the template is not evidence the value ships.
        """
        text = _static()
        sentence = "Declaring a slot is not filling it: generate the value, not just the template."
        assert text.count(sentence) == 1

        idx = text.index(sentence)
        window = text[max(0, idx - 400): idx + 400]
        assert "structural formula declares which slots exist" in window
        assert "Before the template is fixed" in window

    def test_slot_clause_leaks_no_task_nouns(self):
        text = _static()
        for bad in ("primer", "BsaI", "GGTCTC", "dna-assembly"):
            assert bad not in text
