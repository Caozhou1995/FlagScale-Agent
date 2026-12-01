"""The external-gain clause: no gain almost always means failure.

Motivating measurement (dna batch 2026-12-01__12-11-33, 2/2 wins): both winning
trials reached the vendor manual or required both readings of one quantity to
pass; the losing trial in the previous batch never gained a fact it did not
already have and shipped an item at index 0. The point of the sentence is the
STRENGTH of the stake -- a run that gains nothing external is not merely weaker,
it almost always fails -- so that fetching is not treated as optional polish.

Gates:
  1. The sentence is present verbatim in the rendered prompt.
  2. It sits in the UP escape route (section 6), where the decision to fetch is
     made -- not floating elsewhere.
  3. Generic wording only: no task name, no domain noun.
"""

from pathlib import Path

PROMPT = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
TEXT = PROMPT.read_text(encoding="utf-8")

_SENTENCE = "MEASURED: no external gain -> near-certain failure."


def test_sentence_present():
    assert _SENTENCE in TEXT


def test_sentence_sits_in_the_up_route():
    up = TEXT.index("UP — change the level:")
    tail = TEXT[up:up + 1200]
    assert _SENTENCE in tail, "the stake must sit where the fetch decision is made"


def test_wording_is_generic():
    low = _SENTENCE.lower()
    for token in ("dna", "primer", "clamp", "bsai", "ggtctc", "neb", "oligotm"):
        assert token not in low


_DEGRADED = "A marker saying bytes ARRIVED"


def test_a_degraded_reading_is_not_a_failed_fetch():
    """A fetch whose bytes arrived is a reading in hand, not a refusal.

    Measured: web_fetch's PDF/truncated markers say the file WAS downloaded and
    only its text layer or length was lost, yet a guard classified them as
    "nothing was fetched" and told the caller to switch sources. The prompt must
    say the same thing the tool does, or the agent re-fetches a document it is
    already holding.
    """
    from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC

    assert _DEGRADED in SYSTEM_PROMPT_STATIC
    i = SYSTEM_PROMPT_STATIC.index(_DEGRADED)
    tail = SYSTEM_PROMPT_STATIC[i:i + 260].lower()
    for word in ("truncated", "undecodable", "no text layer", "use it", "do not re-fetch"):
        assert word in tail, (word, tail)
