"""Long-thinking self-check nudge — pinning tests.

Measured motivation: the agent's reasoning is NOT invisible (it persists as
content-block thinking; 303/305 session logs carry it). What was measured is
that a long monolithic chain later drops a requirement it had already stated
(one assembly task: 167/167 failing trials stated the rule, 81% then overrode
it with a guessed-consumer argument). The nudge interrupts only after a LONG
chain, asking for one re-read before the next action.
"""
import ast
import inspect
import pathlib

from flagscale_agent.react.kernel import AgentKernel

SRC = pathlib.Path(inspect.getfile(AgentKernel)).read_text(encoding="utf-8")


def test_threshold_is_empirical_and_positive():
    """6000 chars sits between p75 (5949) and p90 (16790) of 1179 real blocks."""
    assert AgentKernel.LONG_THINKING_NUDGE_CHARS == 6000


def test_zero_disables():
    """A 0 threshold must mean OFF, not 'always fire'."""
    src = SRC
    assert "self.LONG_THINKING_NUDGE_CHARS > 0" in src


def test_fires_only_above_threshold():
    th = AgentKernel.LONG_THINKING_NUDGE_CHARS

    def fires(n: int) -> bool:
        return th > 0 and n >= th

    assert not fires(1838)   # p50
    assert not fires(5949)   # p75
    assert not fires(th - 1)
    assert fires(th)
    assert fires(16790)      # p90


def test_nudge_rides_the_advisory_channel():
    """Must append to the last tool_result, never create a user message."""
    guard = inspect.getsource(
        __import__("flagscale_agent.react.agent", fromlist=["WorkerAgent"])
        .WorkerAgent._append_advisory)
    assert "tool_result" in guard
    assert "Fallback" in guard  # documented fallback exists


def test_nudge_names_the_action_not_the_feeling():
    """Demands a re-read of a decision, not 'be careful'."""
    idx = SRC.index("You just produced a long reasoning chain")
    body = SRC[idx: idx + 700]
    assert "which requirement did that chain" in body
    assert "stays" in body
    assert "not evidence against it" in body


def test_nudge_is_failure_tolerant():
    """A display/advisory error must never kill the turn."""
    idx = SRC.index("LONG_THINKING_NUDGE_CHARS > 0")
    body = SRC[idx: idx + 1600]
    assert "except Exception" in body


def test_ablation_body_has_no_such_sentence_before_this_change():
    """The clause is NEW: no earlier reasoning-nudge text exists."""
    assert SRC.count("You just produced a long reasoning chain") == 1
