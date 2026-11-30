"""The advisory-label escape and the `requires` gate must both stay closed.

Observed (batch 2026-11-30__22-57-21 / dna-assembly__8BSoKSC L914):
    "Decision: no clamp. Rationale recorded: NEB unreachable (403 on 3 routes),
     and the clamp is an efficiency recommendation, not part of the site geometry"
It had already quoted the convention correctly; it dropped the element because it
classified the convention as a *recommendation* rather than a *requirement*, and
because the old E9 turnstile was the word "requires" — which it had just decided
was not met. Both escapes are closed in the prompt text below.
"""
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
FLAT = " ".join(SRC.read_text(encoding="utf-8").lower().split())


def test_advisory_label_is_not_an_exclusion():
    # the label the trial used must be named and voided, in E9 itself
    assert 'a "recommendation" label excludes nothing' in FLAT
    # and the only thing that may still exclude it is a quoted rule
    assert "only a quoted rule does" in FLAT


def test_requires_is_no_longer_the_turnstile():
    # the old wording gated shipping on the standard *requiring* the element;
    # a trial could (and did) declare "not required" and walk through.
    assert "the unread standard or a remembered vendor convention requires" not in FLAT
    assert "the unread standard states or the field's practice does" in FLAT


def test_recommended_is_listed_among_the_unjustified_cut_labels():
    assert '"canonical" or "recommended" with no quoted rule behind it is an unjustified cut' in FLAT


def test_the_cut_still_requires_a_quoted_rule():
    # positive control: the admissibility bar itself must not weaken
    assert "no quoted rule behind it is an unjustified cut — it stays" in FLAT
