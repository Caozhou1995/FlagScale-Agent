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

"""Retry-state accounting for INTERRUPTED LLM streams.

The user-visible symptom this covers:

    [04:09:57] | ✓ | 136.3s | ↑0 | ↓0

Two independent defects produced it once an endpoint dropped a stream:

1. ``_call_llm_stream`` skipped its retry as soon as ANY content had arrived
   (``if content_parts or tool_calls: break``), so a connection severed after
   the first token was accepted as a finished answer and never retried.
2. Providers emit their usage chunk in the TAIL of a COMPLETED stream
   (openai_provider.py:219, anthropic_provider.py:1059), so that same broken
   stream carried no usage — and ``usage.get(...) or 0`` turned "unknown" into
   a measured-looking zero in the end-of-call row.
"""

import io
import os
from unittest.mock import MagicMock, Mock, patch

import pytest

from flagscale_agent.react import display
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.memory import Memory
from flagscale_agent.react.plan import TaskPlan


class ScriptedProvider:
    """A provider whose each ``chat_stream`` call replays one script."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = 0

    def count_tokens(self, *a, **k):
        return 100

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: ""

    def chat_stream(self, messages, tools, **kwargs):
        self.calls += 1
        yield from self.behaviour[min(self.calls - 1, len(self.behaviour) - 1)]()


def text(s):
    return [{"type": "text", "content": s}]


def usage(i=1000, o=200):
    return {"type": "usage", "input_tokens": i, "output_tokens": o}


def drop_after_text(s="HALF-ANSWER"):
    yield from text(s)
    raise ConnectionResetError("peer reset after first token")


def drop_immediately():
    raise ConnectionResetError("429 on connect")
    yield  # pragma: no cover


def clean_answer(s="FULL-ANSWER", i=1000, o=200):
    yield from text(s)
    yield usage(i, o)
    yield {"type": "done"}


def make_agent(provider):
    cfg = AgentConfig(api_key="k", provider="anthropic", max_context_tokens=50000)
    return WorkerAgent(cfg, _provider=provider, _memory=Mock(spec=Memory),
                       _task_plan=Mock(spec=TaskPlan))


def stream_once(provider):
    agent = make_agent(provider)
    buf = io.StringIO()
    with patch("sys.stdout", buf):
        resp, use = agent._call_llm_stream([{"role": "user", "content": "hi"}], [])
    return resp, use, buf.getvalue()


def capture(fn, *a, **kw):
    buf = io.StringIO()
    with patch.object(display, "_print",
                      side_effect=lambda *x, **k: buf.write(str(x[0]) if x else "")):
        fn(*a, **kw)
    return buf.getvalue()


# ── 1. A mid-stream drop is RETRIED and the partial text is discarded ────

def test_mid_stream_drop_is_retried_and_partial_text_is_dropped():
    prov = ScriptedProvider([drop_after_text, clean_answer])
    resp, use, _ = stream_once(prov)

    assert prov.calls == 2, "an interrupted stream must be retried"
    assert resp["content"] == "FULL-ANSWER", (
        "the retry's answer must REPLACE the partial one — concatenating them "
        "would enter history as one broken message: " + repr(resp["content"]))
    assert "HALF-ANSWER" not in (resp["content"] or "")
    assert resp["truncated"] is False
    assert use.get("input_tokens") == 1000 and use.get("output_tokens") == 200


def test_mid_stream_retry_label_says_the_partial_was_abandoned():
    prov = ScriptedProvider([drop_after_text, clean_answer])
    _, _, out = stream_once(prov)
    assert "ABANDONED" in out, "the already-printed partial must be disowned on screen"


# ── 2. Exhausted retries: keep the text, report it as interrupted ────────

def test_exhausted_retries_flag_truncated_and_keep_the_partial():
    prov = ScriptedProvider([drop_after_text])          # every attempt breaks
    resp, use, out = stream_once(prov)

    assert prov.calls == 3, "1 initial attempt + max_stream_retries(2)"
    assert resp["content"] == "HALF-ANSWER", "real partial work is kept, not thrown away"
    assert resp["truncated"] is True, "the caller must know the answer is incomplete"
    assert use == {}, "no usage chunk can exist on a stream that never completed"
    assert "giving up" in out


# ── 3. The retry budget is PER CALL, not per session ────────────────────

def test_retry_budget_resets_between_calls():
    prov = ScriptedProvider([drop_immediately])
    agent = make_agent(prov)

    attempts = []
    for _ in range(2):
        prov.calls = 0
        with patch("sys.stdout", io.StringIO()):
            with pytest.raises(ConnectionResetError):
                agent._call_llm_stream([{"role": "user", "content": "hi"}], [])
        attempts.append(prov.calls)

    assert attempts == [3, 3], f"budget must reset per LLM call, got {attempts}"


# ── 4. The row itself: unknown usage is never printed as a measured 0 ────

def test_llm_done_prints_question_marks_when_usage_is_unknown():
    out = capture(display.llm_done, 136.3, None, None,
                  interrupted=True, usage_known=False)
    assert "↑?" in out and "↓?" in out
    assert "↑0" not in out and "↓0" not in out, (
        "0 is a MEASUREMENT; an interrupted stream has no measurement at all")
    assert "✓" not in out, "an interrupted call must not be reported as a clean success"
    assert "interrupted" in out


def test_llm_done_still_reports_a_clean_success_normally():
    out = capture(display.llm_done, 12.0, 1234, 567)
    assert "✓" in out and "↑1,234" in out and "↓567" in out
    assert "?" not in out and "interrupted" not in out


def test_llm_done_interrupted_with_cached_usage_still_shows_the_numbers():
    out = capture(display.llm_done, 9.5, 10, 2, interrupted=True, usage_known=True)
    assert "⚠" in out and "↑10" in out and "↓2" in out
    assert "↑?" not in out


# ── 5. The turn/session totals are a LOWER BOUND when a call is unknown ──

def test_turn_summary_marks_the_total_as_a_lower_bound():
    out = capture(display.turn_summary, 3, 40.0, 900, 120,
                  session_input_tokens=5000, session_output_tokens=800,
                  usage_unknown_calls=2)
    assert "2 calls unknown" in out
    assert "≥↑900" in out and "≥↓120" in out
    assert "≥↑5,000" in out and "≥↓800" in out


def test_turn_summary_unchanged_when_every_call_is_accounted():
    out = capture(display.turn_summary, 3, 40.0, 900, 120,
                  session_input_tokens=5000, session_output_tokens=800)
    assert "unknown" not in out and "≥" not in out
    assert "↑900 ↓120" in out and "Σ↑5,000 ↓800" in out
