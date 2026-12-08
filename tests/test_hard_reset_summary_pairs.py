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

"""Regression tests: the hard_reset summary request must be a valid tool-pair sequence.

Sibling session 48a54d7b degraded to the programmatic fallback with this gateway
body (verbatim, request_id 2d117c55-e4fd-4ec5-9bb3-06e8ef5ce07a):

    BadRequestError: Error code: 400 - {'error': {'type': '<nil>', 'message':
    'messages.483: `tool_use` ids were found without `tool_result` blocks
    immediately after: call_00_ET_6Pf0UHqU5V3GbvVXb3Kt0235. Each `tool_use`
    block must have a corresponding `tool_result` block in the next message.'}}

call_00_ET_6Pf0UHqU5V3GbvVXb3Kt0235 is the ``hard_reset`` tool_use ITSELF. The
summary is generated inside that tool's ``execute()``, i.e. before its own
``tool_result`` is appended to the history, and ``_generate_hard_reset_summary``
copied the RAW ``history.messages`` — the one path that does not go through
``HistoryManager.get_messages()``, whose ``_synthesize_missing_tool_results``
repairs exactly this forward orphan.
"""

from types import SimpleNamespace

import pytest

from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.history import HistoryManager


# ── The rule, copied verbatim from the gateway's own 400 body ───────────────

def unanswered_tool_use_ids(messages):
    """Ids of ``tool_use`` blocks not answered by the IMMEDIATELY next message.

    Implements only the gateway sentence quoted in this module's docstring:
    "Each `tool_use` block must have a corresponding `tool_result` block in the
    next message." A trailing assistant tool_use with NO next message is not
    flagged (the rule speaks about the next message).
    """
    bad = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        pending = [
            b.get("id") for b in content
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")
        ]
        if not pending:
            continue
        answered = set()
        if i + 1 < len(messages):
            nxt = messages[i + 1]
            if nxt.get("role") == "user" and isinstance(nxt.get("content"), list):
                for b in nxt["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        answered.add(b.get("tool_use_id"))
        bad.extend(t for t in pending if t not in answered)
    return bad


class _RecordingProvider:
    """Fake provider: records the request, then rejects it if the gateway rule is broken."""

    def __init__(self):
        self.sent = None

    def chat_stream(self, messages, tools, **kwargs):
        self.sent = messages
        bad = unanswered_tool_use_ids(messages)
        if bad:  # same rejection the gateway issues
            raise ValueError(
                f"messages.N: `tool_use` ids were found without `tool_result` "
                f"blocks immediately after: {', '.join(bad)}"
            )
        return iter([{"type": "text", "content": "SUMMARY_FROM_FAKE_PROVIDER"}])


def _history_ending_in_hard_reset_call():
    """State at the instant ``hard_reset`` executes: its own tool_use is unanswered."""
    hm = HistoryManager()
    hm.set_system_prompt("You are an agent.")
    hm.append({"role": "user", "content": "continue the 8-node run"})
    hm.append({"role": "assistant", "content": [
        {"type": "text", "text": "Context is full; resetting."},
        {"type": "tool_use", "id": "call_HARD_RESET", "name": "hard_reset",
         "input": {"reason": "Context 86% with only 58 evictable messages"}},
    ]})
    return hm


def _agent_stub(hm, provider):
    return SimpleNamespace(history=hm, provider=provider)


class TestGatewayRuleChecker:
    """Calibration: the checker must go RED on a hand-built violation."""

    def test_detects_forward_orphan(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_X", "name": "evict", "input": {}}]},
            {"role": "user", "content": [{"type": "text", "text": "no result here"}]},
        ]
        assert unanswered_tool_use_ids(msgs) == ["call_X"]

    def test_accepts_answered_pair(self):
        msgs = [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_X", "name": "evict", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_X", "content": "ok"}]},
        ]
        assert unanswered_tool_use_ids(msgs) == []


class TestHardResetSummaryRequest:
    """The summary request must not carry the hard_reset call's unanswered tool_use."""

    def test_summary_request_has_no_unanswered_tool_use(self):
        hm = _history_ending_in_hard_reset_call()
        provider = _RecordingProvider()
        out = WorkerAgent._generate_hard_reset_summary(_agent_stub(hm, provider))

        # The request was actually sent (otherwise nothing was checked)
        assert provider.sent is not None
        assert unanswered_tool_use_ids(provider.sent) == []
        # ... and the summary path still produced text (repair, not silent failure)
        assert out == "SUMMARY_FROM_FAKE_PROVIDER"

    def test_summary_request_answers_the_pending_hard_reset_call(self):
        """Repair is INSERTION: the call stays visible with a synthesized result."""
        hm = _history_ending_in_hard_reset_call()
        provider = _RecordingProvider()
        WorkerAgent._generate_hard_reset_summary(_agent_stub(hm, provider))

        ids = set()
        for msg in provider.sent:
            content = msg.get("content")
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        ids.add(b.get("tool_use_id"))
        assert "call_HARD_RESET" in ids

    def test_history_itself_is_untouched(self):
        """The repair must not mutate real history (the tool_result is appended for real later)."""
        hm = _history_ending_in_hard_reset_call()
        provider = _RecordingProvider()
        before = list(hm._messages)
        WorkerAgent._generate_hard_reset_summary(_agent_stub(hm, provider))
        assert hm._messages == before
        assert unanswered_tool_use_ids(hm._messages) == ["call_HARD_RESET"]


class TestPreservedBoundaryStaysValid:
    """Second half of the same rule: a reset whose boundary lands mid-pair."""

    def test_reset_boundary_landing_on_a_tool_result_still_sends(self):
        hm = HistoryManager()
        hm.set_system_prompt("sys")
        hm.append({"role": "user", "content": "go"})
        # pair 1, fully answered
        hm.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_A", "name": "read_file", "input": {}}]})
        hm.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_A", "content": "data"}]})
        # pair 2, fully answered
        hm.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_B", "name": "read_file", "input": {}}]})
        hm.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_B", "content": "data2"}]})

        # preserve_last_n=1 puts the boundary ON a tool_result (its tool_use dropped)
        hm.hard_reset("CONTINUATION", preserve_last_n=1)
        sent = hm.get_messages()
        assert unanswered_tool_use_ids(sent) == []
        # the orphan tool_result must not reach the request either
        for msg in sent:
            content = msg.get("content")
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        assert b.get("tool_use_id") in ("call_A", "call_B")

    def test_reset_boundary_landing_on_an_assistant_tool_use_still_sends(self):
        hm = HistoryManager()
        hm.set_system_prompt("sys")
        hm.append({"role": "user", "content": "go"})
        hm.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_A", "name": "read_file", "input": {}}]})
        hm.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_A", "content": "data"}]})
        hm.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_B", "name": "read_file", "input": {}}]})

        # preserve_last_n=2 keeps the unanswered tail tool_use: the forward orphan
        hm.hard_reset("CONTINUATION", preserve_last_n=2)
        assert unanswered_tool_use_ids(hm.get_messages()) == []
