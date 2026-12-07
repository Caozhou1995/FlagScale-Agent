import re
from flagscale_agent.react import prompt as P

S = P.SYSTEM_PROMPT_STATIC


def test_judging_command_must_follow_the_write():
    """Bytes on disk are not a working artifact: the task's own judging command
    must be run and its real exit code / wall time / output read."""
    key = ("Then run the command the task says will judge the artifact and read "
           "its real exit code, wall time and output: bytes on disk are not a "
           "working artifact.")
    assert key in S


def test_judging_command_sits_after_the_readback_decision():
    # ORDER, not mere presence: the sentence must follow READ BACK YOUR OWN DECISION
    rb = S.index("READ BACK YOUR OWN DECISION")
    jc = S.index("run the command the task says will judge the artifact")
    assert rb < jc


def test_judging_command_names_the_three_facts():
    for tok in ("exit code", "wall time", "output"):
        assert tok in S


def test_prompt_budget_still_respected():
    assert len(S) <= 56000
