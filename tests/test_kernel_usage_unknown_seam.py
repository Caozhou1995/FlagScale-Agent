# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Kernel <-> display seam for token accounting on interrupted streams.

The user-visible bug: a row like

    [04:09:57] | ✓ | 136.3s | ↑0 | ↓0

That zero is not a measurement. Providers emit their usage chunk only at the
TAIL of a completed stream, so a stream that breaks mid-answer (or a server
that rejected `stream_options={"include_usage": True}`) yields NO usage at
all. The kernel used to coerce that absence into 0 and print a green check.

These tests drive the REAL AgentKernel loop (not a mock of it) and assert the
two things that must hold together:

  * `KernelResult.usage_unknown_calls` counts the call whose usage never came
    (so the turn summary can say "N calls unknown" instead of understating the
    spend), and the token totals do NOT absorb a fabricated zero;
  * `display.llm_done` is told `usage_known=False` (and `interrupted=True` for
    a truncated stream), which is what makes the row print `↑? ↓?` / `⚠`
    instead of `✓ | ↑0 | ↓0`.

Falsifier: if the kernel passed zeros, `llm_done` would receive 0/0 with
`usage_known=True` — the assertion on the captured kwargs would fail.
"""

import types
from unittest.mock import MagicMock

from flagscale_agent.react.guard import GuardRegistry
from flagscale_agent.react.kernel import AgentKernel, KernelDeps


class _History:
    def __init__(self):
        self._msgs = []

    def __len__(self):
        return len(self._msgs)

    def get_messages(self):
        return list(self._msgs)

    def append(self, msg):
        self._msgs.append(msg)

    def report_actual_tokens(self, n):
        pass

    # Attribute-style access some kernel helpers use.
    @property
    def messages(self):
        return list(self._msgs)


def _drive(responses, usages, max_iterations=1):
    """Run the real kernel over `responses`, returning (result, llm_done_calls)."""
    display = MagicMock()
    config = types.SimpleNamespace(
        max_iterations=max_iterations, max_continuations=200, mode="auto",
        _turn_count=0,
    )

    state = {"n": 0}

    def call_llm_fn(messages, schemas, **kw):
        i = state["n"]
        state["n"] += 1
        resp = responses[min(i, len(responses) - 1)]
        usage = usages[min(i, len(usages) - 1)]
        return dict(resp), dict(usage)

    provider = MagicMock()
    provider.format_assistant_message.side_effect = (
        lambda resp: {"role": "assistant", "content": resp.get("content", "")})

    deps = KernelDeps(
        provider=provider,
        history=_History(),
        tool_registry=MagicMock(),
        judge=MagicMock(),
        guard_registry=GuardRegistry(),
        config=config,
        display=display,
        get_schemas_fn=lambda: [],
        inject_message_fn=lambda msg: None,
        append_tool_results_fn=lambda results: None,
        format_tool_result_fn=lambda tid, r: {},
        execute_tools_fn=lambda tcs: ["ok"] * len(tcs),
        is_context_limit_error_fn=lambda e: False,
        call_llm_fn=call_llm_fn,
    )
    result = AgentKernel(deps).run_turn()
    return result, display.llm_done.call_args_list


def _sig(call):
    """(elapsed, input_tokens, output_tokens, kwargs) of one display.llm_done call.

    Positional args matter: llm_done(elapsed, input_tokens, output_tokens, ...)
    passes the two token counts POSITIONALLY. Reading only .kwargs would make
    every token assertion vacuously true (`None == None`).
    """
    a = call.args + (None, None, None)
    return a[0], a[1], a[2], (call.kwargs or {})


def test_truncated_stream_with_no_usage_is_counted_not_zeroed():
    """The reported row: content arrived, then the stream broke, no usage."""
    result, calls = _drive(
        [{"content": "half an answer", "truncated": True}],
        [{}],
    )

    assert result.usage_unknown_calls == 1, (
        "the call whose usage never arrived must be counted, not treated as "
        f"a free call (got usage_unknown_calls={result.usage_unknown_calls})")
    # No fabricated zeros in the turn totals.
    assert result.input_tokens == 0
    assert result.output_tokens == 0

    assert len(calls) == 1
    _el, in_tok, out_tok, kw = _sig(calls[0])
    assert kw.get("usage_known") is False, (
        f"display must be told the usage is unknown, got {kw!r}")
    assert kw.get("interrupted") is True, (
        "a shortened stream must be flagged interrupted so the row is not green")
    assert in_tok is None and out_tok is None, (
        f"an unknown usage must pass None (not 0) so the row prints '?': "
        f"got in={in_tok!r} out={out_tok!r}")


def test_healthy_stream_reports_usage_and_no_unknown_count():
    """Positive bound: the normal path still measures real numbers."""
    result, calls = _drive(
        [{"content": "a full answer"}],
        [{"input_tokens": 1200, "output_tokens": 340}],
    )

    assert result.usage_unknown_calls == 0
    assert result.input_tokens == 1200
    assert result.output_tokens == 340

    _el, in_tok, out_tok, kw = _sig(calls[0])
    assert kw.get("usage_known") is True
    assert kw.get("interrupted") is False
    assert in_tok == 1200, f"row must carry the measured prompt tokens, got {in_tok!r}"
    assert out_tok == 340, f"row must carry the measured completion tokens, got {out_tok!r}"


def test_cache_tokens_are_part_of_the_prompt_side():
    """cache read/creation are prompt tokens on this contract; keep including them."""
    result, _ = _drive(
        [{"content": "ok"}],
        [{"input_tokens": 100, "output_tokens": 7,
          "cache_read_input_tokens": 900,
          "cache_creation_input_tokens": 50}],
    )
    assert result.input_tokens == 1050
    assert result.output_tokens == 7
    assert result.usage_unknown_calls == 0
