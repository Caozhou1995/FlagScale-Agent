"""Anchor for the DERIVE-FROM-THE-PROCESS clause.

History: an earlier revision taught the agent to enumerate template SLOTS
(`[prefix][marker][payload][tail]`) and to check its generating line's slot
list. Two dna-assembly runs showed this did not help: the model reasoned
correctly about the physics and still shipped a primer with no 5' clamp,
because no abstract slot list forces a quantity the process itself imposes.
The user's ruling: drop the slot/template machinery outright — it was form
constraint, not understanding — and instead require the agent to RE-RUN the
describing process on the delivered bytes and let required quantities fall
out of the process geometry.

These tests pin: (1) the clause exists, (2) the slot machinery is GONE, so a
future edit cannot quietly reintroduce form-only constraints.
"""

import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT = os.path.join(HERE, "flagscale_agent", "react", "prompt.py")


def _static():
    src = open(PROMPT, encoding="utf-8").read()
    start = src.index('SYSTEM_PROMPT_STATIC = """') + len('SYSTEM_PROMPT_STATIC = """')
    end = src.index('"""', start)
    return src[start:end]


def test_process_clause_is_present():
    s = _static()
    assert "DERIVE FROM THE PROCESS, NOT THE FORM." in s
    assert "RE-RUN that process" in s


def test_process_clause_is_not_a_slot_list():
    """The replacement must talk about the process, not about schema slots."""
    s = _static()
    i = s.index("DERIVE FROM THE PROCESS, NOT THE FORM.")
    clause = s[i:i + 900]
    assert "process" in clause.lower()
    for banned in ("[prefix][marker][payload][tail]", "PARSED-FORM TRIGGER"):
        assert banned not in clause


def test_slot_machinery_is_removed():
    s = _static()
    for gone in (
        "PARSED-FORM TRIGGER",
        "A structural formula declares which slots exist",
        "Declaring a slot is not filling it",
        "PARSE-SCHEMA: dissect a structured file",
    ):
        assert gone not in s, f"old form-only clause still present: {gone}"


def test_process_clause_names_no_task_nouns():
    s = _static()
    i = s.index("DERIVE FROM THE PROCESS, NOT THE FORM.")
    clause = s[i:i + 900]
    for noun in ("primer", "BsaI", "overhang", "clamp", "dna"):
        assert noun not in clause, f"task noun leaked into clause: {noun}"
