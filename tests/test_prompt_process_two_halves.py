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

"""Ablation-pinned tests for "A PROCESS HAS TWO HALVES" in the system prompt.

Why this clause exists (measured, not remembered): in dna-assembly
(job 2026-12-09__14-22-50 / dna-assembly__5GUnf5v, reward=0) the agent derived
the Type IIS cut geometry correctly, re-ran its own digestion+ligation
simulation, and certified the design with it -- but its simulation modelled only
*what the product must equal*. The enzyme's requirement that the recognition
site carry flanking duplex (>=1 nt, usually 4-6, 5' of the site) was outside the
model, so the reverse primers were delivered with the site at index 0 and the
check stayed green. The agent had even written, for the forward primer, that the
5' prefix is discarded ("setting P4 ... is cosmetic") -- i.e. it knew the
element was free and omitted it on the partner primer.

So the rule pinned here is the ESSENCE, not the case: a process model has two
halves (output equality AND preconditions for it to run at all); when the named
authority states a rule the model cannot derive, the authority wins; the region a step
consumes is what that step acts on, so its requirements attach there even when
the product never carries it; and a rule applies to every item it covers, not
to the one being worked on.

Every assertion below can turn red: the clause is removed in `_ablated()` and
each token test is re-run against the ablated string.
"""

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as S


def _flat(text: str) -> str:
    return " ".join(text.split())


FLAT = _flat(S)

HEAD = "A PROCESS HAS TWO HALVES"
ANCHOR_BEFORE = "then compute it that way."
ANCHOR_AFTER = "A quoted rule can land on the wrong side."
TOKENS = (
    "what must be true for it to RUN AT ALL",
    "the authority wins",
    "The region a step CONSUMES is what that step ACTS ON",
    "Absence from the final product is never evidence",
    "Apply the rule to EVERY item it covers",
)


def _ablated() -> str:
    """S with the whole two-halves clause removed (the ablation arm)."""
    start = S.index(HEAD)
    end = S.index(ANCHOR_AFTER)
    return S[:start] + S[end:]


def test_clause_present():
    assert HEAD in FLAT
    for tok in TOKENS:
        assert tok in FLAT, tok


def test_clause_sits_inside_the_process_derivation_rule():
    """It must be a continuation of DERIVE FROM THE PROCESS, not a stray line."""
    i_before = S.index(ANCHOR_BEFORE)
    i_head = S.index(HEAD)
    i_after = S.index(ANCHOR_AFTER)
    assert i_before < i_head < i_after


def test_authority_wins_comes_before_the_consumed_region_rule():
    """Order carries the meaning: the tie-break first, then why the part a step
    touches cannot be reasoned away because it does not reach the product."""
    i_auth = S.index("the authority wins")
    i_region = S.index("The region a step CONSUMES is what that step ACTS ON")
    i_every = S.index("Apply the rule to EVERY item it covers")
    assert i_auth < i_region < i_every


def test_ablation_reddens_every_token():
    """If removing the clause left every token test green, the tests measure
    nothing. Each token must disappear with the clause."""
    ablated = _flat(_ablated())
    assert HEAD not in ablated
    for tok in TOKENS:
        assert tok not in ablated, tok


def test_prompt_budget_still_respected():
    assert len(S) <= 56000
