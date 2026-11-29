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

"""The blind-spot reader's ROUND COUNT is a recall floor, not a tuning knob.

Why this file exists (measured 2026-11-29, trial 4ieAUmA): the region DID arrive
-- `rounds=1 contributed=1 empty=0 errored=0 lines=6` -- but none of its six
lines named the dimension the task's named standard leaves unpinned, and the
agent locked a 4-slot construction at 09:55:38 that never had a slot for it. One
sample of "what does this statement leave undetermined" is one sample: the blind
spots a single pass surfaces are exactly the ones a second pass would have
added. The class had already been raised to 5, then cut to 1 on 2026-11-24 as a
mechanism-verification unit; the verification finished and the setting was never
restored, so the code's own stated binding constraint (RECALL, not wall-clock)
was being violated by the setting itself.

Two things must stay true, and each can independently go red:
  1. the shipped value is a MULTI-sample value (a single pass cannot honour a
     recall floor);
  2. raising it costs NO extra wall-clock, because every round is fanned out on
     one pool under a SINGLE shared deadline. If a future edit turned the rounds
     serial, this test must redden BEFORE the change buys a 5x latency tail.
"""

import inspect
import time

from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.tools.read_task_statement import TaskStatementReadersTool


def test_shipped_round_count_is_multi_sample():
    rounds = getattr(WorkerAgent, "_BLINDSPOT_ROUNDS", 1)
    assert rounds >= 5, (
        f"blind-spot rounds is {rounds}; one pass is one SAMPLE of what a "
        "statement leaves undetermined, so a recall floor needs several"
    )


def test_rounds_are_fanned_out_concurrently_under_one_deadline():
    """The cost claim: N rounds, ~1 round of wall clock.

    Guard the MECHANISM, not just the number: if the fan-out is replaced by a
    serial loop, five rounds become five deadlines and the setting above stops
    being free.
    """
    src = inspect.getsource(TaskStatementReadersTool.read_blindspots)
    assert "ThreadPoolExecutor" in src, "rounds must fan out on a pool"
    assert "for _ in range(rounds)" in src, "one future per round"
    # A single shared deadline computed once, before the futures are awaited.
    assert src.count("time.monotonic() + deadline_s") == 1
    assert "shutdown(wait=False" in src, "teardown must not wait on a straggler"


def test_slow_rounds_do_not_multiply_the_wall_clock():
    """Behavioural, not structural: 5 slow rounds cost ~1 round, not 5."""

    class _Slow:
        delay = 0.12

        def __init__(self):
            self._task_text = "TASK"
            self._blindspot_deadline_s = 5.0
            self._last_blindspot_stats = {}

        def _read_blindspots_one(self):
            time.sleep(self.delay)
            return "• PRESENCE: an element the standard requires, carries-vs-omits"

        _union_blindspot_lines = staticmethod(TaskStatementReadersTool._union_blindspot_lines)

    r = _Slow()
    t0 = time.monotonic()
    lines = TaskStatementReadersTool.read_blindspots(r, rounds=5)
    elapsed = time.monotonic() - t0
    assert lines, "the union must survive"
    assert r._last_blindspot_stats["rounds"] == 5
    assert elapsed < _Slow.delay * 3, (
        f"5 rounds took {elapsed:.2f}s vs one round {_Slow.delay}s -- the fan-out "
        "is no longer concurrent, so raising rounds now costs wall clock"
    )
