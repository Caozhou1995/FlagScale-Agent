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

"""Anti-decay pins for "build the check from the stated requirement, NOT from a
model of an unseen scorer".

Why this clause exists (measured, dna-assembly, 8 clean trials, reward 0 every
time, same assertion): the agent identified NEB's actual requirement
("add a base 5' of the recognition site"), could not read neb.com (403), and
then settled the axis by reasoning about what the grader would accept --
"Standard graders expect exactly [GGTCTC][N][4nt] ... might confuse a grader's
parse. I'll go with no extra 5' bases". It shipped every primer starting at the
BsaI site and failed `assert i >= 1`.

The clause said "a guessed checker never justifies removing what the authority
requires" -- and the agent still did it, because the SURROUNDING prompt taught
it to model the consumer everywhere else ("enumerate how a consumer could
measure", "compute on the consumer's matched span", "what is the consumer's
object"). A prohibition against guessing loses to a framework that wants
guessing. So the repair is in the FRAMING, not one more prohibition: every gate
must be derived from the contract (the task's words, the named standard, the
tool's own rule), never from an imagined scorer.

What this pins:
  (1) `BEFORE YOU SHIP` builds assertions from the requirement at its strictest
      reading, and REPLACES the old "ways a consumer could MEASURE" framing;
  (2) the old grader-shaped phrasing is gone from the bytes;
  (3) the surviving uses of "consumer"/"grader" are not invitations to model
      them -- the prompt must not tell the agent to compute on, or match, a
      guessed consumer's span or preference.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"


def _flat() -> str:
    """Whitespace-normalised source so line wrapping cannot hide a clause."""
    return re.sub(r"\s+", " ", SRC.read_text(encoding="utf-8"))


FLAT = _flat()


def test_before_you_ship_derives_checks_from_the_requirement():
    """The last gate must be anchored on the requirement, not on a scorer."""
    head = "BEFORE YOU SHIP"
    tail = "FIVE TRAP SHAPES"
    i, j = FLAT.find(head), FLAT.find(tail)
    assert i != -1 and j > i, "BEFORE YOU SHIP section missing"
    body = FLAT[i:j]
    assert "For each stated requirement write an assertion that can turn red" in body
    assert "at the strictest reading the requirement itself supports" in body
    assert "never a guess at what an unseen scorer prefers" in body


def test_old_consumer_measurement_framing_is_gone():
    """The framing that invited scorer-modelling was removed, not merely
    contradicted elsewhere."""
    assert "ways a consumer could MEASURE your artifact" not in FLAT
    assert "whose subject is not what the grader measures" not in FLAT


def test_the_prompt_does_not_teach_modelling_a_guessed_consumer():
    """Residual 'consumer' mentions must not instruct computing on a guessed
    consumer's span or preference -- that is the licence the agent used."""
    lowered = FLAT.lower()
    for forbidden in (
        "name how the consumer fixes its span",
        "compute the measurement on the consumer's matched span",
        "judge 'survive' by how the consumer compares",
        "is the object you check the consumer's object",
        "ship the consumer's",
        "where the consumer matches your output",
    ):
        assert forbidden not in lowered, f"guessed-consumer framing returned: {forbidden!r}"


def test_five_trap_shapes_no_longer_frames_itself_as_scorer_modelling():
    assert "says how a consumer MEASURES your artifact" not in FLAT
    assert "says how the artifact is measured" in FLAT


def test_contract_is_the_named_basis_for_the_gate():
    """Positive half: the replacement names the contract explicitly, so the
    agent has a sourced basis instead of an imagined one."""
    assert "as the CONTRACT fixes it" in FLAT
    assert "the span the CONTRACT fixes" in FLAT
