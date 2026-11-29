"""Every mechanism the prompt NAMES must still be registered in agent.py.

The 2026-11-29 review found the prompt saying "the block requires a command you
never ran in this step" and "W3 is a reading, not a ritual" while
SystemPromptRemindGuard -- the only thing that ever produced such a block or
defined W0-W4 -- had been DISABLED on 2026-11-18 (agent.py, one commented-out
`guard_registry.register(...)`). The prompt was describing a mechanism that no
longer runs, so the agent was told to satisfy something that would never ask.

A doctrine may outlive its guard; a REFERENCE to a runtime mechanism may not.
This lint separates the two by checking the vocabulary the prompt uses about the
harness: every such word must correspond to a guard that is actually
registered. It is a grep over two real files, not an opinion.

Deliberately NOT checked: words the agent owns (agent-behaviour doctrine such as
"the delivered bytes", "your own artifact") and the prompt's own markers
([TASK_COMPLETE], [NEED_USER_INPUT]) -- those are conventions the prompt itself
defines, so they need no runtime counterpart.
"""
from __future__ import annotations

import re
from pathlib import Path

import flagscale_agent.react
import flagscale_agent.react.agent as agent_mod
from flagscale_agent.react import prompt as P

REACT_DIR = Path(flagscale_agent.react.__file__).parent
AGENT_SRC = Path(agent_mod.__file__).read_text(encoding="utf-8")
PROMPT_SRC = Path(P.__file__).read_text(encoding="utf-8")

#: (vocabulary the prompt uses about the harness, the guard class that must be
#: live for the sentence to be true). A term listed here is a PROMISE that the
#: prompt is speaking about runtime, not about the agent's own conduct.
MECHANISM_TERMS = {
    "the block": "SystemPromptRemindGuard",
    "RISK SWEEP": "SystemPromptRemindGuard",
    "W0 UNVERIFIED": "SystemPromptRemindGuard",
    "W3 FRESH PROBE": "SystemPromptRemindGuard",
    "W4 TRAP SHAPES": "SystemPromptRemindGuard",
    "[TimeBudget]": "TimeBudgetGuard",
}


def _registered_classes() -> set[str]:
    """Guard classes actually REGISTERED -- commented-out lines do not count."""
    out = set()
    for line in AGENT_SRC.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue  # a commented registration is exactly the bug this catches
        for m in re.finditer(r"guard_registry\.register\((?:self\._)?(\w+)", stripped):
            out.add(m.group(1))
    return out


def test_prompt_names_no_disabled_mechanism() -> None:
    live = _registered_classes()
    assert live, "could not read any registered guard -- the parser, not the prompt"
    offenders = []
    for term, guard in MECHANISM_TERMS.items():
        if term in PROMPT_SRC and guard not in live:
            offenders.append(f"{term!r} -> {guard} (not registered)")
    assert not offenders, (
        "the prompt speaks about a runtime mechanism that is not registered, so "
        "it tells the agent to satisfy something that will never run:\n  "
        + "\n  ".join(offenders))


# ── ablation: the predicate must go RED on the exact 2026-11-18 shape ─────────

def _offenders(prompt_src: str, agent_src: str) -> list[str]:
    live = set()
    for line in agent_src.split("\n"):
        st = line.strip()
        if st.startswith("#"):
            continue
        for m in re.finditer(r"guard_registry\.register\((?:self\._)?(\w+)", st):
            live.add(m.group(1))
    return [f"{t} -> {g}" for t, g in MECHANISM_TERMS.items()
            if t in prompt_src and g not in live]


def test_ablation_detects_a_commented_out_registration() -> None:
    """The real shape: registration present but commented out."""
    agent = ("# guard_registry.register(SystemPromptRemindGuard())\n"
             "guard_registry.register(PollSpacingGuard())\n")
    assert _offenders("the block requires a command never run in this step.", agent)


def test_ablation_passes_once_the_registration_is_live() -> None:
    agent = "guard_registry.register(SystemPromptRemindGuard())\n"
    assert not _offenders("the block requires a command never run in this step.", agent)
