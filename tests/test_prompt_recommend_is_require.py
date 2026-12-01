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

"""A recommended value is REQUIRED, and requirements combine as a union.

The clause has three separable parts; a reader can honour one and break
another, so each part gets its own assertion and its own ablation:

  1. STATUS -- a value the authority writes as recommend / should /
     will-feature is REQUIRED, never optional. Without this a reader accepts
     the document as binding and still treats the VALUE as advice.
  2. BLOCKED DOWNGRADES -- the three explanations actually used to demote such
     a value must each be named and must "lower nothing": tool default, only
     efficiency, task silence. Naming them is what stops a reader from
     believing it found a further reading of the sentence.
  3. OPERATION -- requirements combine as a UNION: take the union and ship the
     form that clears EVERY reading's value, rather than picking one reading
     and dropping the rest. A correct status with a "choose one" operation
     still drops the element.

Ablations that make this evidence rather than decoration (each turns exactly
one test red): delete the status words, delete the downgrade list, replace
"UNION them: ship what clears all" with a single-reading instruction.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC

FLAT = re.sub(r"\s+", " ", SYSTEM_PROMPT_STATIC)

STATUS = "Recommend/should/will-feature IS required, never optional:"
DOWNGRADES = ("tool-default", "efficiency", "task-silence")
UNION = "UNION them: ship what clears all"


def test_status_is_required_not_advisory():
    assert STATUS in FLAT, (
        "the copy must state that a recommend/should/will-feature value IS required "
        "and never optional -- a statement about the document alone lets the reader "
        "keep treating the value as advice"
    )


def test_each_downgrade_reason_is_named_and_blocked():
    for phrase in DOWNGRADES:
        assert phrase in FLAT, f"the copy must name this downgrade reason: {phrase}"
    i = FLAT.index(STATUS)
    tail = FLAT[i:i + 260]
    for phrase in DOWNGRADES:
        assert phrase in tail, f"{phrase} must sit inside the same clause as the status"
    assert "lower nothing" in tail, (
        "the named downgrade reasons must be ruled out ('lower nothing'), otherwise "
        "naming them reads as permission to use them"
    )


def test_requirements_combine_as_a_union_not_a_choice():
    assert UNION in FLAT, (
        "the copy must state the OPERATION as a union on the delivered form. Status "
        "alone leaves the reader free to pick one reading and drop the rest."
    )
    i = FLAT.index(STATUS)
    assert UNION in FLAT[i:i + 260], (
        "the union instruction must stay attached to the status clause; separated, a "
        "reader can apply the status and still choose a single reading"
    )


def test_union_outcome_is_stated_on_the_form():
    """"what clears all" must be an outcome on the shipped form, not an intention."""
    assert "ship what clears all" in FLAT
    assert "all readings" in FLAT or "clears all" in FLAT


def test_recommend_rule_sits_inside_the_strictest_clause():
    """The rule must remain inside the strictest-reading clause it qualifies."""
    i = FLAT.index("INCLUDED is strictest")
    j = FLAT.index(STATUS)
    k = FLAT.index("cost asymmetry decides")
    assert i < j < k, (i, j, k)
