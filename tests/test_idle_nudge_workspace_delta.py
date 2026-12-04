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

"""The idle nudge must carry a MEASURED workspace fact, not only advice.

WHY (measured, 2026-12-04 17:36 gpt2-codegolf trial): the idle gate DID fire —
three times, escalating to `structural`, with `_force_tool_next` armed — and the
run still produced zero write_file/edit_file calls and zero deliverable bytes.
So "the model was not reminded" is FALSE as an explanation, and adding more
reminder prose cannot fix it. The reminder was asking the model to converge
without telling it the one observable thing it could not see: whether anything
it had derived was on disk at all.

These tests drive the real `_ws_delta_line` but SUPPLY the two snapshots, because
the split logic under test is "given these changed paths, what do we say" — a
real-filesystem write cannot reach it for a scratch path (`/tmp` is not walked
unless the workspace is there), which is exactly how a first version of this
file produced a false green: the probe file never entered the snapshot at all.

NEGATIVE CONTROLS (each one is a way the line becomes false):
  1. A scratch-only delta must NOT be reported as workspace progress. In the
     measured trial the only deltas all run were /tmp/p.py ... /tmp/p4.py —
     real bytes, zero of them where a task reads its answer. A line that said
     "4 files changed" there would have told the model it was progressing.
  2. When the WORKSPACE ITSELF lives under /tmp (the case of this machine's own
     test workspace), the cwd test must win over the prefix test, or a real
     deliverable gets labelled scratch and the line claims "no delivered answer
     exists" about the answer. Found by running the first version on this exact
     layout — it produced that false line.
  3. No baseline => empty line. A claim about a delta that was never measured
     is the guess this mechanism exists to remove.
"""

from __future__ import annotations

import os
import time

import pytest

from flagscale_agent.react import kernel as K


def _mk_kernel(before, after):
    """Kernel stub whose snapshot calls are scripted (no filesystem walk)."""
    k = K.AgentKernel.__new__(K.AgentKernel)
    k._ws_snap_at_tool = before
    return k


@pytest.fixture
def scripted(monkeypatch):
    """Install a scripted _snapshot_roots for the module under test."""
    state = {"after": {}}

    def fake_snapshot(extra_roots=None):
        return state["after"]

    monkeypatch.setattr(K, "_snapshot_roots", fake_snapshot)
    return state


def test_no_baseline_emits_nothing(scripted):
    """A delta that was never measured must not be asserted."""
    scripted["after"] = {"/app/x.py": (1, 10)}
    k = _mk_kernel(before=None, after=None)
    assert k._ws_delta_line() == ""


def test_zero_delta_says_nothing_landed(scripted, tmp_path, monkeypatch):
    """Baseline present, nothing changed: the line must say the disk holds no
    new derivation — the fact the gpt2 run needed to see."""
    monkeypatch.chdir(tmp_path)
    snap = {"/app/old.py": (1, 10)}
    scripted["after"] = dict(snap)
    k = _mk_kernel(before=dict(snap), after=None)
    line = k._ws_delta_line()
    assert "WORKSPACE MEASURED" in line
    assert "0 candidate artifact files" in line


def test_workspace_write_is_reported_as_workspace(scripted, tmp_path, monkeypatch):
    """POSITIVE control: a deliverable written in the workspace is reported,
    at a workspace path, with no 'scratch' label."""
    monkeypatch.chdir(tmp_path)
    before = {}
    scripted["after"] = {str(tmp_path / "answer.py"): (2, 11)}
    k = _mk_kernel(before=before, after=None)
    line = k._ws_delta_line()
    assert "1 candidate artifact file(s)" in line
    assert "answer.py" in line
    assert "scratch" not in line, line


def test_scratch_only_write_is_not_progress(scripted, monkeypatch):
    """NEGATIVE control 1 (the measured trial shape): a delta confined to /tmp
    while the workspace lives elsewhere is a probe, not a delivered answer.

    cwd is set to this repo's own tests dir because tmp_path lives under /tmp on
    this host, which would make the two roots coincide and the branch
    unreachable — the reason a first version of this test went falsely green.
    """
    monkeypatch.chdir(os.path.dirname(os.path.abspath(__file__)))
    assert not os.getcwd().startswith("/tmp/"), "workspace must be outside /tmp"
    before = {}
    scripted["after"] = {"/tmp/p1.py": (3, 12)}
    k = _mk_kernel(before=before, after=None)
    line = k._ws_delta_line()
    assert "scratch" in line, line
    assert "no delivered answer exists yet" in line
    assert "at a workspace path" not in line


def test_workspace_under_tmp_is_not_labelled_scratch(scripted, tmp_path, monkeypatch):
    """NEGATIVE control 2: the cwd test must precede the /tmp prefix test."""
    monkeypatch.chdir(tmp_path)
    if not str(tmp_path).startswith("/tmp/"):
        pytest.skip("tmp_path is not under /tmp on this host; branch unreachable")
    before = {}
    scripted["after"] = {str(tmp_path / "deliverable.py"): (4, 13)}
    k = _mk_kernel(before=before, after=None)
    line = k._ws_delta_line()
    assert "scratch" not in line, (
        "the workspace's own deliverable was labelled scratch: " + line
    )
    assert "no delivered answer exists yet" not in line
    assert "deliverable.py" in line


def test_mixed_delta_names_both_halves(scripted, monkeypatch, tmp_path):
    """A run that wrote a probe AND a deliverable must say both, so the model
    can tell which of its bytes a reader would actually collect."""
    ws = os.path.dirname(os.path.abspath(__file__))
    monkeypatch.chdir(ws)
    before = {}
    scripted["after"] = {
        "/tmp/probe.py": (5, 14),
        os.path.join(ws, "answer.py"): (6, 15),
    }
    k = _mk_kernel(before=before, after=None)
    line = k._ws_delta_line()
    assert "at a workspace path" in line and "answer.py" in line, line
    assert "scratch" in line and "probe.py" in line, line


def test_nudge_payload_carries_the_measured_line(scripted, monkeypatch):
    """THE COMPOSITION POINT: computing the line is not delivering it.

    A slot that exists only in `_ws_delta_line` and never reaches the injected
    message would pass every test above and change no run. This drives the real
    `_idle_nudge` and reads the message it actually appended.
    """
    monkeypatch.chdir(os.path.dirname(os.path.abspath(__file__)))
    scripted["after"] = {}  # zero delta -> the line must say nothing landed

    class _Display:
        def warn(self, *_a, **_k):
            pass

    class _Result:
        stop_reason = None

    k = K.AgentKernel.__new__(K.AgentKernel)
    k._ws_snap_at_tool = {"/app/old.py": (1, 10)}
    k._idle_think_rounds = 10 ** 6          # past the round floor
    k._last_toolcall_ts = time.time() - 10 ** 6   # past the time interval
    k._cap_retries = 0
    k._force_tool_next = False
    k._thinking_cap_override = None
    k._squeeze_steps = 0
    d = type("D", (), {})()
    d.history = []
    d.display = _Display()

    state = k._idle_nudge({"content": "", "thinking": ""}, d, _Result())
    assert state == "fired", state
    msg = d.history[-1]["content"]
    assert "WORKSPACE MEASURED" in msg, (
        "the measured line was computed but never injected: " + msg[:400]
    )
    assert "0 candidate artifact files" in msg
