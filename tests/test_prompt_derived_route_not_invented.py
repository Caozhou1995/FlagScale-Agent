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

"""An address derived from an observed path pattern is a ROUTE, not an invention.

Observed failure: a solver wrote down the host's own manual path, then discarded
it with "Hmm invented address." and never issued the request — while a sibling
run on the same host fetched that exact URL and read the document. The clause
below is the rule that failure violates; it must stay in the prompt.
"""

from flagscale_agent.react import prompt as prompt_mod


def test_derived_address_is_a_route_clause_present():
    text = prompt_mod.SYSTEM_PROMPT_STATIC
    assert "An address DERIVED from a pattern you observed on that host is a candidate ROUTE" in text
    assert 'never the word "invented"' in text
    # A page refusal is not the failed request that would close the route.
    assert "a 403 on the page is not that request" in text


def test_the_clause_sits_in_the_evidence_section():
    """It must qualify the route enumeration, not float somewhere unrelated."""
    text = prompt_mod.SYSTEM_PROMPT_STATIC
    anchor = "A failed ROUTE is not a missing FACT: exhaust the routes"
    i = text.find(anchor)
    j = text.find("An address DERIVED from a pattern you observed")
    assert i != -1 and j != -1
    assert 0 < j - i < 1200, "the clause drifted away from the routes rule it qualifies"


def test_budget_holds():
    # RULING RECORDED (2026-12-02): 55_500 -> 56_000, USER-AUTHORIZED +500
    # ("放在A，提升500预算") for the prior-vs-posterior ranking rule, seated as
    # the FIRST sentence of E9 (positional: the axis is decided there).
    assert prompt_mod.PROMPT_BUDGET == 56_000
    assert prompt_mod.prompt_len() <= prompt_mod.PROMPT_BUDGET
