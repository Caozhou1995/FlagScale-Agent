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

"""prior_posterior guard — keep "what I assumed" separated from "what I read".

WHY THIS IS A GUARD AND NOT PROMPT TEXT
Measured on the dna-assembly task line (61 settled trials): 100% of the
clamp_0 failures had already stated the correct rule somewhere in their own
trace, and 81% then removed it with a sentence of the form "the grader
probably parses it like X, so it is fine". The rule was never missing — it
never entered the todo list. Prompt clauses aimed at this have been saturated
for five rounds (see memory insight/agent/prose_cannot_change_action_candidates):
prose changes the wording of a reason, not the set of actions the model
considers.

So this guard does not argue. It re-injects a SHORT, decision-shaped reminder
on a fixed cadence (every INJECT_EVERY non-meta tool calls), so the split
appears at the moment of the decision rather than once at 25% of the budget
where it was ignored twice with zero uptake.

THE TWO HALVES, AND THE ASYMMETRY THAT MATTERS
  PRIOR      — a belief you did not read this session: a convention,
               "usually", "the standard is", "probably fine", or a model of
               what the scorer likely does. A prior may not decide anything.
  POSTERIOR  — an EXPERIMENT RESULT you produced, or the verbatim text of an
               EXTERNAL AUTHORITY you actually read (a vendor page, a spec, a
               library's own output). That is the ONLY thing that may close a
               question or overrule a prior.

A posterior is explicitly NOT your own earlier reasoning, not your thinking
log, not your own recap of what you concluded. Re-reading your own thinking
establishes what you BELIEVED, which is not evidence about the world — it can
confirm a wrong belief with perfect fidelity. This is the exact failure the
guard exists to stop, so `thinking_search`/`recall_search` are named in the
PRIOR column, never in the POSTERIOR one.
"""

from __future__ import annotations

from typing import Any, Dict

from flagscale_agent.react.guard import Guard, GuardContext, GuardVerdict


class PriorPosteriorGuard(Guard):
    """Cadenced PRIOR / POSTERIOR separation check.

    Advisory only (never blocks): the failure it addresses is a silently
    faulty decision, and a block at this layer would just be overridden. The
    lever is cadence + shortness, not coercion.
    """

    name = "prior_posterior"
    priority = 84  # Low — advisory, just above knowledge_skill

    # Cadence in EXECUTED non-meta tool calls. 5 was chosen to match the
    # knowledge_skill guard the user pointed at: small enough that the reminder
    # lands several times inside a 25-minute run, large enough not to drown the
    # context. Cost per injection is ~1.1k chars.
    INJECT_EVERY = 5

    # Meta bookkeeping must not advance the counter, or an agent doing memory /
    # plan / recall work would receive nothing but meta reminders.
    _META_TOOLS = frozenset((
        "evict", "recall", "recall_search", "thinking_search",
        "plan_status", "plan_create", "plan_update",
        "memory_read", "memory_list", "memory_write",
        "proposal",
    ))

    # Tools that ACQUIRE an external authority used to reset the cadence. That
    # was MEASURED to be wrong (batch 2026-12-02__19-56): one trial ran 1675+
    # lines with ZERO injections because every step was a self-check shell call
    # that reset the counter, while its sibling received 2. The reminder then
    # reaches the agents that need it least and misses the ones that need it
    # most. So the cadence is now a FIXED interval — 5, 10, 15, ... — and
    # nothing resets it. A fixed beat is the only form that is guaranteed to
    # arrive for every trial regardless of tool mix.
    _EVIDENCE_TOOLS = frozenset()

    def __init__(self) -> None:
        self._calls_since_evidence = 0

    def check_pre(self, ctx: GuardContext) -> GuardVerdict | None:
        """Decide nothing here — counting belongs to check_post.

        MEASURED BUG (batch 2026-12-02__20-46, trial VucSHQH): the kernel runs
        check_pre for EVERY call of a turn before ANY of them executes, and
        check_post only afterwards. When a turn issues 3 parallel shell calls,
        check_pre sees the same counter 3 times (n+1, n+1, n+1) and only the
        call that lands exactly ON the multiple fires. A turn whose batch
        straddles the beat (e.g. 4 calls then 3, or 3 then 3) never lands on it
        — so a trial that batches its tools, which is the efficient way to
        work, could run its whole trajectory with zero reminders. That is the
        same starvation this guard was fixed for, arriving through a different
        door. Counting must happen where the count is actually authoritative:
        after execution, one call at a time.
        """
        return None

    def _text(self, calls_since: int) -> str:
        return (
            f"[PriorPosterior] {calls_since} tool calls. Before your next decision, "
            "establish WHAT THE THING IS before you compute anything about it.\n"
            "  TRUTH FIRST: every quantity in the deliverable stands for something "
            "in the world — a physical object, a standard's defined term, a named "
            "tool's actual behaviour. Say what it is, in the field's own words, "
            "BEFORE you pick a formula: what physically pairs, what the standard "
            "says the term covers, what the tool actually does when run. A number "
            "chosen first and justified afterwards is the shape this reminder "
            "exists to stop — it fits your arithmetic and misses the thing. When "
            "the definition and your convenient formula disagree, the definition "
            "wins; when you cannot state the definition you are not ready to compute, you "
            "are ready to go read — and the definition is the FIELD'S, not the "
            "word's everyday sense: a name a diagram puts on a segment marks where "
            "a process put it, never that the process excludes it.\n"
            "  REPEAT THE TEST PER ITEM: one object satisfying the definition says "
            "nothing about the next one. Items with different boundaries get "
            "different values from the same rule, so check each, and if two "
            "readings of the definition both survive, compute under both and ship "
            "the one the field's OWN MECHANISM makes true — what physically "
            "pairs, what the named term covers, what the tool does when run, "
            "what the field's own standard prescribes; "
            "coverage (satisfy both) is only for rivals no mechanism ranks.\n"
            "  THE LAW: EVERY PRIOR THAT YOUR NEXT STEP DEPENDS ON MUST BE PAIRED "
            "WITH A POSTERIOR THAT COULD CONTRADICT IT. This is not a preference "
            "about rigor; it is the reason answers are wrong. A prior you have not "
            "double-checked is not a mild risk — it is the exact place your "
            "artifact will be wrong, and you will not feel it, because a prior "
            "always feels like knowledge. So for each belief the step rests on, "
            "name the posterior that checks it. A belief you cannot pair is not a "
            "belief you may build on: pairing it IS your next action.\n"
            "  PRIOR = anything you did not read this session: a convention, "
            "\"usually\", \"the standard is\", \"probably fine\", a guess about how "
            "a later reader parses the bytes. YOUR OWN EARLIER REASONING AND YOUR "
            "THINKING LOG ARE PRIORS TOO — they record what you believed, not what "
            "is true, so re-reading them reproduces a wrong belief with perfect "
            "fidelity. thinking_search / recall_search establish a PRIOR, never a "
            "posterior.\n"
            "  POSTERIOR (the only thing that may check a prior): an EXPERIMENT "
            "RESULT you produced (a command's output, a number printed, a byte read "
            "back from the delivered artifact), the VERBATIM text of an EXTERNAL "
            "AUTHORITY you actually read (the vendor page, the spec, the library's "
            "own help/output), or the physics/domain fact that fixes what the "
            "artifact MUST do. Anchored on truth — the field's own rules plus the "
            "effect the task wants — never on a guess about how an unseen reader "
            "will score it: that guess is a PRIOR and cannot check anything.\n"
            "  A PRIOR ABOUT THE MECHANISM NEEDS A POSTERIOR ABOUT THE MECHANISM. "
            "Beliefs about what is true of the world (how a named tool behaves, "
            "what an enzyme/reaction requires, what a format guarantees) are not "
            "checked by the artifact coming out self-consistent: the artifact can "
            "agree with your wrong premise perfectly. They need the source, the "
            "tool's own output, or a run that would fail if the premise were false. "
            "Ask: if this belief of mine were wrong, would what I just ran have "
            "come out differently? If not, it checked nothing.\n"
            "  ASK WHAT THE NUMBER IS BEFORE WHETHER IT PASSES: which words in the "
            "requirement name this quantity, and where do those words put the two "
            "ends? A value that only makes sense under a span you chose yourself "
            "is your arithmetic talking, not the requirement. Self-consistency "
            "under your own convenient reading is not evidence.\n"
            "  ACTIONS: (1) list every belief the next step rests on and mark each "
            "VERIFIED (you can quote the output/line) or UNVERIFIED. (2) An "
            "UNVERIFIED belief that a stated OR recommended requirement depends on "
            "gets one evidence attempt NOW — fetch the named source, run the tool, "
            "or read the delivered bytes back. (3) If no route yields it, ship the "
            "STRICTEST reading it could demand and satisfy it in the bytes; derive the "
            "missing fact from the artifact itself — never drop "
            "the element, and never let a guess at an unseen reader delete a "
            "requirement. (4) A sentence that reverses something you already read "
            "this session ('let me recall...') is checked against that reading "
            "FIRST, by quoting it. (5) Before delivery, ask of the delivered bytes: "
            "what does the requirement SAY this value is, and does the byte on disk "
            "carry that, or only a number your own formula produced? Your formula "
            "passing is not the requirement passing. "
            "(6) A requirement you READ or PRODUCED evidence for goes into the "
            "ACTIVE plan NOW: plan_update(action='update_acceptance', step_id=<the "
            "step that emits that artifact>, acceptance=[... every existing item ... "
            "plus this one]). An element held only in your reasoning is the one "
            "your next rewrite drops; one carried in the step's acceptance is "
            "re-rendered every turn and cannot vanish.\n"
            "  (7) ANNOUNCING A CHECK IS NOT RUNNING IT. The moment a sentence of "
            "yours says what you are about to do ('let me read the file', 'I'll "
            "check X') and the next thing you produce is more reasoning, you have "
            "swapped the posterior for a plan of one, and the belief does not get "
            "checked. The tool call IS the next action, not the one after the next "
            "thought. If re-reading your own recollection feels cheaper than "
            "reading the file, that feeling is the prior defending itself.\n"            "  (8) READ BACK YOUR OWN DECISION. After the step meant to carry "
            "a decision, read the delivered bytes and name where it appears; a "
            "decision absent from the bytes was never carried out, and every "
            "later check inherits the gap. A thought is not an act.\n"
            "  FAILURE SHAPES (other runs, not facts about THIS task — take the "
            "shape, never the content):\n"
            "   (a) You read the requirement, wrote it down, and a later sentence "
            "of yours calls it \"optional / just a convention / probably fine\" — "
            "the element then disappears at the line that GENERATES the artifact, "
            "not at the line that read it. The reading was never wrong; the drop "
            "happened downstream, which is why your self-check still reads green.\n"
            "   (b) Numbers smooth over an undefined thing. You tune values until the "
            "checks you are looking at go green and call it done — without ever "
            "having said what the quantity IS, so the green measures your own "
            "arithmetic rather than the thing in the world. The tell: your "
            "justification is \"by construction it satisfies the bound\" rather than "
            "\"this is what it physically/definitionally is, and that is why it "
            "lands here\". Ask instead: what am I actually measuring, and would a "
            "person who knows this field agree that this span is what I say it is?"
            "\n"
            "   (c) You settled every element still on your list and never "
            "re-questioned one your prior had already deleted: an element removed "
            "before the list was written is absent from every check, so no later "
            "run recovers it. Derive the list from the AUTHORITY'S structure, "
            "never from what you already believe.\n"
            "   (d) A PLACEHOLDER reaches the output, and your check cannot see it. "
            "Notation in a diagram or a standard's sketch — N, X, \"any base\", "
            "\"<insert here>\" — names a SLOT in the rule, not characters to copy: "
            "understanding what the slot means is not the same act as evaluating it "
            "at the line that generates the artifact, and the literal survives "
            "exactly there. The second half is what hides it: if the checker "
            "re-uses the generator's own literal (the same constant, the same "
            "template string), the two sides agree by construction and no run can "
            "go red. Ask of the delivered bytes: what alphabet/domain does the "
            "requirement say this field lives in, and is every character in it? "
            "Then ask who is reading: a checker you wrote counts only if it parses "
            "the OUTPUT the way an independent reader would — from the bytes alone, "
            "with its own literals, never sharing the generator's.\n"
            "   (e) THE REQUIREMENT WAS READ AND STILL NEVER REACHED THE BYTES. The "
            "generating line's template has fixed slots; a requirement with no slot "
            "there cannot appear in the output no matter how often you restate it, "
            "and your check stays green because it exercises the same slots. Read "
            "your generating line as a formula: write down the slot list, then ask "
            "of each requirement you believe you satisfied — which slot carries it, "
            "and what value does it hold at that line? No slot, no delivery. Seeing "
            "the requirement is not the act that puts it in the product.\n"
            "   (f) THE RIGHT COUNT ON THE WRONG SIDE. A requirement that places "
            "something relative to a named feature carries two independent facts: how "
            "far, and which side. A number satisfies only the first. When you write "
            "the generating line, ask what your template does to each fact — the same "
            "element pre-pended instead of appended keeps the count identical and the "
            "meaning inverted, and no length, count or membership check of yours will "
            "notice. So state the placement as an ordered fact about the artifact, in "
            "the requirement's own words ('X sits on the 5\' side of Y' means X "
            "precedes Y), then check the ORDER in the bytes you are about to ship, not "
            "the presence of each part.\n"
            "   (g) THE PAIRED POSTERIOR CANNOT SEE THE ELEMENT. You paired each prior "
            "with a posterior, so the prior counts as checked. Ask what the posterior "
            "you chose actually OBSERVES. If a later process removes, consumes, strips "
            "or rewrites part of what you build, then a check run on what SURVIVES that "
            "process is blind to exactly that part: the step can be missing entirely "
            "and the check stays green. Simulate the removal and ask where the element "
            "must still be visible - upstream of the consuming step, or in the "
            "intermediate you never inspect - and point the check THERE. A posterior "
            "that only sees the residue is not a check on the recipe. Equally, a "
            "falsifier that a wrong element would survive is not a falsifier: name the "
            "observation that would DIFFER if that element were absent, and if your "
            "current one would not, it is not yet a posterior.\n"
            "   (h) THE CHECKLIST IS YOURS, THE REQUIREMENT IS NOT. When you enumerate "
            "what the artifact must contain, the list usually comes from memory and "
            "from what you already thought of - so an element you never thought of "
            "is not 'dropped', it was never on the list, and (a)-(g) cannot see it. "
            "Derive the list from the AUTHORITY'S OWN STRUCTURE, not from your "
            "recollection: read the named standard / the tool's own output / the "
            "format's definition, split its own sentence or diagram into the parts it "
            "names, and make one item per part. A category you invented (a name you "
            "chose, a step you summarised) never removes one of those parts. If the "
            "authority is unreachable, that makes the list MORE necessary, not less: "
            "write down every slot the FORMAT itself must have, then fill each. And "
            "ask of your list: which element could a person who knows this field name "
            "that I have not written? That gap is your next action.\n"
        )

    def _persist_call_count(self, ctx: GuardContext) -> bool:
        """Advance the counter for an ACTUALLY-EXECUTED tool call.

        Mirrors check_pre's skip rules, but post-execution so a blocked or
        never-run call cannot advance the count. A result carrying the
        [BLOCKED BY GUARD] marker did not happen. Nothing else resets it: the
        beat is fixed at every INJECT_EVERY executed calls.
        """
        name = ctx.tool_name
        if not name:
            return False
        if name in self._META_TOOLS:
            return False
        result = str(getattr(ctx, "tool_result", "") or "")
        if "[BLOCKED BY GUARD]" in result:
            return False
        if name in self._EVIDENCE_TOOLS:  # intentionally empty: never resets
            self._calls_since_evidence = 0
            return True
        self._calls_since_evidence += 1
        return True

    def check_post(self, ctx: GuardContext) -> GuardVerdict | None:
        """Advance the count, then inject ON the beat — per executed call.

        This is the only place the count is authoritative: a blocked call is
        skipped, and parallel calls of one turn arrive here one at a time, so a
        batched turn cannot step over the multiple.
        """
        before = self._calls_since_evidence
        if not self._persist_call_count(ctx):
            return None
        # Fire when the count CROSSES a beat, not only when it lands ON one.
        # Within one turn the calls arrive here one at a time, so "land on the
        # multiple" would still miss whenever a batch steps over it (3 then 3
        # jumps 3 -> 6 and never equals 5). Crossing is the property that makes
        # the interval fixed in the only sense that matters: every trial gets
        # reminded, whatever its tool batching.
        if self._calls_since_evidence // self.INJECT_EVERY > before // self.INJECT_EVERY:
            return GuardVerdict.inject(
                self._text(self._calls_since_evidence),
                reason="prior_posterior_check",
                category="prior_posterior",
            )
        return None

    def reset_turn(self) -> None:
        """No per-turn state to clear: the counter is deliberately per-run so
        the cadence cannot be dodged by turn boundaries."""
        return None
