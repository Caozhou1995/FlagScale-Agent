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

"""A recommended value IS a required value.

Why this file exists (measured 2026-12-01, two parallel trials on ONE prompt
byte string): both trials read the vendor document and quoted the sentence that
carries the 5' flanking-base rule, whose wording is "6 recommended". Both then
reasoned that a *recommended* value is not *required*, and shipped site@0:
  - trial SzL7dgx: ctrf passed=0, tests/test_outputs.py:49 "assert 0 >= 1";
  - trial q3LxCL8: ctrf passed=1 (it happened to satisfy the same axis).
The older copy said a "recommend"/"should" sentence "still carries its
requirement" -- a statement about the DOCUMENT, which the agent could accept
while still treating the recommended VALUE as optional. The copy now says the
value itself is what ships.

Deleting or softening that sentence must turn this file red; that ablation is
what makes it evidence instead of decoration.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC

FLAT = re.sub(r"\s+", " ", SYSTEM_PROMPT_STATIC)


def test_recommend_is_a_requirement_and_the_value_ships():
    assert '"Recommend" or "should" IS a requirement' in FLAT, (
        "the copy must say a recommended/should value IS a requirement, not that "
        "the sentence merely carries one"
    )
    assert "ship the recommended value" in FLAT, (
        "the copy must name the ACTION for the recommended value (ship it), so a "
        "reader cannot agree with the rule and still omit the value"
    )


def test_recommend_rule_sits_inside_the_strictest_clause():
    """The rule must remain inside the strictest-reading clause it qualifies."""
    body = FLAT
    i = body.index("INCLUDED is strictest")
    j = body.index('"Recommend" or "should" IS a requirement')
    k = body.index("cost asymmetry decides")
    assert i < j < k, (i, j, k)
