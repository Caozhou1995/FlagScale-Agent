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
model of whoever is assumed to read the bytes".

The failure this prevents: a solver identifies the requirement, then settles the
axis by reasoning about how the output will be read downstream instead of about
what the requirement says, and drops the required element to please that
assumed reader. The repair is in the FRAMING, not one more prohibition: every
gate must be derived from the requirement (the task's words, the named standard,
the tool's own rule), never from an assumed reader.

What this pins:
  (1) `BEFORE YOU SHIP` builds assertions from the requirement at its strictest
      reading, and derives its tolerance from the contract, not from anyone's
      preference;
  (2) the old reader-shaped phrasing is gone from the bytes;
  (3) no residual passage invites modelling an assumed reader of the output.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"


def _flat() -> str:
    """Whitespace-normalised source so line wrapping cannot hide a clause."""
    return re.sub(r"\s+", " ", SRC.read_text(encoding="utf-8"))


FLAT = _flat()


def test_before_you_ship_derives_checks_from_the_requirement():
    """The last gate must be anchored on the requirement, not on a preference."""
    head = "BEFORE YOU SHIP"
    tail = "FIVE TRAP SHAPES"
    i, j = FLAT.find(head), FLAT.find(tail)
    assert i != -1 and j > i, "BEFORE YOU SHIP section missing"
    body = FLAT[i:j]
    assert "For each requirement — task-stated AND the standard's sub-requirements (E1) — write an assertion that can turn red" in body
    assert "at the strictest reading the requirement itself supports" in body
    assert "never a tolerance you chose yourself" in body


def test_old_reader_modelling_framing_is_gone():
    """The framing that invited modelling an assumed reader was removed, not
    merely contradicted elsewhere."""
    assert "ways a consumer could MEASURE your artifact" not in FLAT
    assert "whose subject is not what the grader measures" not in FLAT
    assert "says how a consumer MEASURES your artifact" not in FLAT


def test_the_prompt_does_not_teach_modelling_an_assumed_reader():
    """No residual passage may instruct computing on, or matching, an assumed
    reader's span or preference -- that is the licence the solver used."""
    lowered = FLAT.lower()
    for forbidden in (
        "name how the consumer fixes its span",
        "compute the measurement on the consumer's matched span",
        "judge 'survive' by how the consumer compares",
        "is the object you check the consumer's object",
        "ship the consumer's",
        "where the consumer matches your output",
    ):
        assert forbidden not in lowered, f"reader-modelling framing returned: {forbidden!r}"


def test_five_trap_shapes_names_the_artifact_not_a_reader():
    assert "says how the artifact is measured" in FLAT


def test_contract_is_the_named_basis_for_the_gate():
    """Positive half: the replacement names the contract explicitly, so the
    solver has a sourced basis instead of an assumed one."""
    assert "as the CONTRACT fixes it" in FLAT
    assert "the span the CONTRACT fixes" in FLAT
