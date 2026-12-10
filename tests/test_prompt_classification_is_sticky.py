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

"""Anti-flip pins: a requirement once stated as required may not be re-classified.

Measured failure this pins down (same prompt family, two neighbouring runs,
identical NEB-unreachable environment, opposite verdicts):

  * run A quoted E9 ("one reading demands -> include") and kept the extra 5'
    bases; the requirement's assertion passed.
  * run B recalled the SAME fact verbatim ("NEB recommends adding 6 bases ...
    or at least 1 base 5' of the site") and then wrote "the canonical Golden
    Gate primer format ... exactly starting with GGTCTC. Adding extra bases is
    optional for digestion efficiency but not required" -- and dropped it.

Both runs could cite something. So a rule that says "do not downgrade" is
satisfied by either side: run B believed it was *reporting* a category, not
downgrading one. The missing operation is a burden of proof on the omitting
side: a label is not a quote, so with no verbatim text forbidding the element
it ships -- and that verdict does not get revisited each time the question
returns.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
FLAT = re.sub(r"\s+", " ", SRC.read_text(encoding="utf-8"))


def _clause() -> str:
    start = FLAT.find("An element a named standard requires is never optional.")
    assert start != -1, "the 'never optional' clause head is missing"
    end = FLAT.find("THE SINGLE VALUE", start)
    assert end != -1, "clause has no following THE SINGLE VALUE section"
    return FLAT[start:end]


def test_omission_needs_a_verbatim_quote():
    body = _clause()
    assert "Once you call something required" in body, "the durability half of the rule is missing"
    assert "only a VERBATIM QUOTE forbidding it drops it" in body, (
        "omission must be gated on a quote, not on a category word"
    )


def test_category_words_are_named_as_labels_not_findings():
    body = _clause()
    assert "are labels, not quotes" in body, (
        "the rule must name the words that masquerade as findings"
    )
    for word in ('"optional"', '"recommended"', '"typical"', '"canonical"'):
        assert word in body, f"{word} must be named explicitly: it is what run B cited"


def test_the_verdict_does_not_get_revisited():
    body = _clause()
    assert "ships each time the question returns" in body, (
        "without this, a second look can silently re-open a settled classification"
    )


def test_sticky_rule_sits_with_the_no_downgrade_rule():
    i = FLAT.find("An element a named standard requires is never optional.")
    # 2026-12-09: the "do not downgrade for an unstated shape" duty now lives in
    # the sentence that forbids closing a choice to fit a shape nobody stated.
    j = FLAT.find("Do not close a choice to fit a shape nobody stated")
    # 2026-12-09: the restored "never your own reclassification of the authority's
    # own word" clause now sits between the two halves of this rule; widen the
    # window so the assertion still checks adjacency (one clause) not distance.
    assert i != -1 and j != -1 and 0 < j - i < 700, (
        "the two halves are one rule and must stay adjacent"
    )


def test_prior_rules_still_present():
    # positive controls: this clause must ADD to, never trade away, the others
    for s in (
        "no clause cancels another",
        "a bet on bytes you did not read",
        "your own note cannot",
        "INCLUDED is strictest",
        "satisfy TOGETHER",
    ):
        assert s in FLAT, f"pre-existing rule lost: {s}"
