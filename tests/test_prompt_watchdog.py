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

"""Tests for the interactive-prompt watchdog.

Scenario: a long interactive session's prompt_toolkit loop wedges — the
process is alive and rendering, but stdin has pending bytes it never reads, so
keystrokes are silently dropped (looks like a frozen terminal).  PromptWatchdog
detects "at prompt + stdin readable but unconsumed" and escalates
SIGWINCH -> SIGINT to force the loop to break and rebuild.

All effects are injected so the decision logic is verified deterministically.
"""

import os
import select
import signal
import termios
import tty

import pytest

from flagscale_agent.react import prompt_watchdog as pw
from flagscale_agent.react.prompt_watchdog import (
    PromptWatchdog,
    force_raw_mode,
    ldisc,
    reset_line_discipline,
    tty_mode,
)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class Recorder:
    def __init__(self, pending=True):
        self.pending = pending
        self.kills = []

    def select(self, r, w, x, timeout):
        return ([r[0]], [], []) if self.pending else ([], [], [])

    def kill(self, pid, sig):
        self.kills.append(sig)


def make_watchdog(at_prompt=True, pending=True, clock=None, interval_effects=None):
    clock = clock or FakeClock()
    rec = Recorder(pending=pending)
    wd = PromptWatchdog(
        is_at_prompt=lambda: at_prompt,
        fd=0,
        threshold=60.0,
        winch_grace=15.0,
        select_fn=rec.select,
        monotonic=clock,
        kill_fn=rec.kill,
        getpid=lambda: 999,
        logger=lambda m: None,
    )
    return wd, rec, clock


class TestPromptWatchdog:
    def test_no_action_when_not_at_prompt(self):
        wd, rec, clock = make_watchdog(at_prompt=False)
        clock.advance(120)
        assert wd.tick() is None
        assert rec.kills == []

    def test_no_action_when_input_not_pending(self):
        # Healthy loop: prompt_toolkit consumed every keystroke, so nothing
        # is pending -> watchdog must stay silent forever.
        wd, rec, clock = make_watchdog(pending=False)
        for _ in range(100):
            clock.advance(10)
            assert wd.tick() is None
        assert rec.kills == []

    def test_no_action_before_threshold(self):
        wd, rec, clock = make_watchdog()
        clock.advance(30)  # < 60s threshold
        assert wd.tick() is None
        assert rec.kills == []

    def test_winch_after_threshold(self):
        wd, rec, clock = make_watchdog()
        clock.advance(1)
        wd.tick()  # arm pending_since
        clock.advance(60)
        assert wd.tick() == "winch"
        assert rec.kills == [signal.SIGWINCH]

    def test_winch_fires_only_once(self):
        wd, rec, clock = make_watchdog()
        clock.advance(1)
        wd.tick()
        clock.advance(60)
        wd.tick()
        clock.advance(5)
        assert wd.tick() is None
        assert rec.kills == [signal.SIGWINCH]

    def test_sigint_after_winch_grace(self):
        wd, rec, clock = make_watchdog()
        clock.advance(1)
        wd.tick()
        clock.advance(60)
        wd.tick()  # SIGWINCH
        clock.advance(15)  # winch_grace
        assert wd.tick() == "sigint"
        assert rec.kills == [signal.SIGWINCH, signal.SIGINT]

    def test_consumed_input_resets_and_never_fires(self):
        # The bug-avoidance case: input becomes consumed (loop healthy again)
        # before the threshold -> pending window resets, no signal.
        wd, rec, clock = make_watchdog()
        clock.advance(1)
        wd.tick()
        clock.advance(30)
        rec.pending = False  # loop consumed it
        assert wd.tick() is None
        rec.pending = True
        clock.advance(30)  # was reset, only 30s since re-arm
        assert wd.tick() is None
        assert rec.kills == []

    def test_on_sigint_callback_invoked(self):
        fired = {"n": 0}

        def cb():
            fired["n"] += 1

        clock = FakeClock()
        rec = Recorder(pending=True)
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            on_sigint=cb,
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=rec.select,
            monotonic=clock,
            kill_fn=rec.kill,
            getpid=lambda: 1,
        )
        clock.advance(1)
        wd.tick()
        clock.advance(60)
        wd.tick()
        clock.advance(15)
        wd.tick()
        assert fired["n"] == 1

    def test_missing_fd_never_fires(self):
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=None,
            select_fn=lambda *a: ([], [], []),
            monotonic=FakeClock(),
            kill_fn=lambda *a: None,
            getpid=lambda: 1,
        )
        wd._fd = None
        assert wd.tick() is None

    def test_backlog_probe_fires_when_fd_clean(self):
        # Second wedge class: the reader consumed the keystroke (fd no longer
        # readable -> select sees nothing) but the key never got dispatched, so
        # the userspace backlog is non-empty. The watchdog must still fire.
        dead = lambda *a: ([], [], [])  # fd permanently clean
        backlog = {"n": 1}
        kills = []
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            pending_probe=lambda: backlog["n"] > 0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=dead,
            monotonic=(clk := FakeClock()),
            kill_fn=lambda pid, sig: kills.append(sig),
            getpid=lambda: 1,
        )
        clk.advance(1)
        wd.tick()  # arm
        clk.advance(60)
        assert wd.tick() == "winch"
        clk.advance(15)
        assert wd.tick() == "sigint"
        assert kills == [signal.SIGWINCH, signal.SIGINT]

    def test_backlog_probe_cleared_resets(self):
        # If the backlog drains (loop recovered), the window resets — no fire.
        dead = lambda *a: ([], [], [])
        backlog = {"n": 1}
        kills = []
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            pending_probe=lambda: backlog["n"] > 0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=dead,
            monotonic=(clk := FakeClock()),
            kill_fn=lambda pid, sig: kills.append(sig),
            getpid=lambda: 1,
        )
        clk.advance(1)
        wd.tick()
        clk.advance(30)
        backlog["n"] = 0  # consumed -> healthy again
        assert wd.tick() is None
        clk.advance(60)
        assert wd.tick() is None
        assert kills == []

    def test_backlog_probe_exception_is_ignored(self):
        # A probe that raises must not crash the watchdog; it degrades to
        # fd-only detection.
        def boom():
            raise RuntimeError("unexpected")

        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            pending_probe=boom,
            select_fn=(lambda *a: ([], [], [])),
            monotonic=FakeClock(),
            kill_fn=lambda *a: None,
            getpid=lambda: 1,
        )
        assert wd.tick() is None

    def test_start_runs_with_only_probe(self):
        # fd is None but a probe exists -> the watcher must still start.
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=None,
            pending_probe=lambda: False,
            interval=100.0,
            kill_fn=lambda *a: None,
            getpid=lambda: 1,
        )
        wd._fd = None
        wd.start()
        assert wd._thread is not None and wd._thread.daemon


class TestForeignTtyReader:
    """Third wedge class: a foreign process drains our terminal's input.

    Detection must fire even though ``select`` sees nothing and the userspace
    backlog is empty (the thief consumed the keys before us). Recovery must
    remove the thief, not SIGINT ourselves.
    """

    @staticmethod
    def _wd(reader, clock, fd_dead=True, backlog=None, **kw):
        fired = {"n": 0, "kills": []}
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            pending_probe=backlog,
            tty_reader_probe=(lambda: reader["present"]),
            on_tty_reader=lambda: fired.__setitem__("n", fired["n"] + 1),
            threshold=60.0,
            winch_grace=15.0,
            select_fn=(lambda *a: ([], [], []) if fd_dead else ([a[0][0]], [], [])),
            monotonic=clock,
            kill_fn=lambda pid, sig: fired["kills"].append(sig),
            getpid=lambda: 1,
        )
        return wd, fired

    def test_reader_fires_and_recovers_after_threshold(self):
        # Foreign reader + fd clean + backlog empty: the exact blind spot.
        clock = FakeClock()
        reader = {"present": True}
        wd, fired = self._wd(reader, clock)
        clock.advance(1)
        assert wd.tick() is None  # arm reader_since
        clock.advance(60)
        assert wd.tick() == "tty_reader"
        assert fired["n"] == 1
        assert fired["kills"] == []  # we do NOT signal ourselves

    def test_reader_fires_only_once(self):
        clock = FakeClock()
        reader = {"present": True}
        wd, fired = self._wd(reader, clock)
        clock.advance(1)
        wd.tick()
        clock.advance(60)
        wd.tick()
        clock.advance(60)
        assert wd.tick() is None
        assert fired["n"] == 1

    def test_no_reader_never_fires(self):
        clock = FakeClock()
        reader = {"present": False}
        wd, fired = self._wd(reader, clock)
        for _ in range(100):
            clock.advance(10)
            assert wd.tick() is None
        assert fired["n"] == 0

    def test_reader_gone_before_threshold_resets(self):
        clock = FakeClock()
        reader = {"present": True}
        wd, fired = self._wd(reader, clock)
        clock.advance(1)
        wd.tick()
        clock.advance(30)
        reader["present"] = False  # thief died / never existed
        assert wd.tick() is None
        reader["present"] = True
        clock.advance(30)  # reset -> only 30s, below threshold
        assert wd.tick() is None
        assert fired["n"] == 0

    def test_reader_takes_precedence_over_input_signals(self):
        # Reader present AND input pending: root-cause recovery wins; we must
        # not send SIGWINCH/SIGINT to ourselves while a thief is active.
        clock = FakeClock()
        reader = {"present": True}
        wd, fired = self._wd(reader, clock, fd_dead=False)
        clock.advance(1)
        wd.tick()
        clock.advance(120)  # well past winch + grace
        assert wd.tick() == "tty_reader"
        assert fired["kills"] == []
        assert fired["n"] == 1

    def test_reader_probe_exception_is_ignored(self):
        def boom():
            raise RuntimeError("unexpected")

        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            tty_reader_probe=boom,
            select_fn=(lambda *a: ([], [], [])),
            monotonic=FakeClock(),
            kill_fn=lambda *a: None,
            getpid=lambda: 1,
        )
        assert wd.tick() is None

    def test_not_at_prompt_resets_reader_window(self):
        clock = FakeClock()
        reader = {"present": True}
        at = {"v": True}
        fired = {"n": 0}
        wd = PromptWatchdog(
            is_at_prompt=lambda: at["v"],
            fd=0,
            tty_reader_probe=lambda: reader["present"],
            on_tty_reader=lambda: fired.__setitem__("n", fired["n"] + 1),
            threshold=60.0,
            select_fn=lambda *a: ([], [], []),
            monotonic=clock,
            kill_fn=lambda *a: None,
            getpid=lambda: 1,
        )
        clock.advance(1)
        at["v"] = False
        wd.tick()  # not at prompt -> reset
        at["v"] = True
        clock.advance(30)
        assert wd.tick() is None  # window was reset
        assert fired["n"] == 0


class TestForeignTtyReadersModule:
    """The /proc scanner that feeds the probe and the reaper."""

    def test_scans_only_tty_stdin_and_excludes_ancestors_and_self(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        victims = {
            "100": "/dev/pts/3",      # foreign tty reader (the thief)
            "200": "/dev/null",       # healthy background job -> skip
            "300": "/dev/pts/3",      # ancestor (our shell) -> skip
            "999": "/dev/pts/3",      # ourselves -> skip
        }
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))

        def fake_readlink(path):
            pid = path.split("/")[2]
            return victims.get(pid, "")

        monkeypatch.setattr(pw.os, "readlink", fake_readlink)
        # 300 is an ancestor of 999.
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: pid == 300)
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: True)

        got = pw.foreign_tty_readers("/dev/pts/3", getpid=lambda: 999)
        assert got == [100]

    def test_only_same_device_matches_not_any_tty(self, monkeypatch):
        # LOAD-BEARING safety: a process on a DIFFERENT tty (another user's
        # shell on a shared host) must never be reported for our device.
        import flagscale_agent.react.prompt_watchdog as pw

        victims = {"100": "/dev/pts/3", "101": "/dev/pts/99"}
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))
        monkeypatch.setattr(
            pw.os, "readlink", lambda path: victims.get(path.split("/")[2], "")
        )
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: False)
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: True)
        assert pw.foreign_tty_readers("/dev/pts/3", getpid=lambda: 999) == [100]

    def test_default_derives_our_own_tty(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        monkeypatch.setattr(pw, "_our_tty_path", lambda fd=0: "/dev/pts/5")
        victims = {"100": "/dev/pts/5", "101": "/dev/pts/6"}
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))
        monkeypatch.setattr(
            pw.os, "readlink", lambda path: victims.get(path.split("/")[2], "")
        )
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: False)
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: True)
        # No tty_path: derives /dev/pts/5 and matches only pid 100.
        assert pw.foreign_tty_readers(getpid=lambda: 999) == [100]

    def test_no_tty_returns_empty(self, monkeypatch):
        # If our own stdin is not a tty, there is nothing to protect.
        import flagscale_agent.react.prompt_watchdog as pw

        monkeypatch.setattr(pw, "_our_tty_path", lambda fd=0: None)
        assert pw.foreign_tty_readers(getpid=lambda: 999) == []

    def test_tty_path_filter(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        victims = {"100": "/dev/pts/3", "101": "/dev/pts/7"}
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))
        monkeypatch.setattr(
            pw.os, "readlink", lambda path: victims.get(path.split("/")[2], "")
        )
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: False)
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: True)
        assert pw.foreign_tty_readers("/dev/pts/7", getpid=lambda: 999) == [101]

    def test_reap_kills_every_reader(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        monkeypatch.setattr(pw, "foreign_tty_readers", lambda *a, **k: [10, 11])
        killed = []

        def kill_fn(pid, sig):
            killed.append((pid, sig))

        out = pw.reap_tty_readers(kill_fn=kill_fn, getpid=lambda: 1)
        assert out == [10, 11]
        assert killed == [(10, signal.SIGKILL), (11, signal.SIGKILL)]

    def test_reap_tolerates_kill_failure(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        monkeypatch.setattr(pw, "foreign_tty_readers", lambda *a, **k: [10, 11])
        killed = []

        def kill_fn(pid, sig):
            if pid == 10:
                raise ProcessLookupError()
            killed.append(pid)

        out = pw.reap_tty_readers(kill_fn=kill_fn, getpid=lambda: 1)
        assert out == [11]  # only the successful kill is reported
        assert killed == [11]

    def test_listdir_failure_returns_empty(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        def boom(p):
            raise OSError("no /proc")

        monkeypatch.setattr(pw.os, "listdir", boom)
        assert pw.foreign_tty_readers(getpid=lambda: 1) == []

    def test_shares_tty_but_not_reading_is_not_a_reader(self, monkeypatch):
        # LOAD-BEARING false-positive guard: a process whose stdin is the SAME
        # tty device but which is NOT blocked in the tty read path (tmux/ssh/
        # sibling shell/sleep) must never be reported. Matching the device
        # alone reaped innocent processes on an idle terminal.
        import flagscale_agent.react.prompt_watchdog as pw

        victims = {"100": "/dev/pts/3", "101": "/dev/pts/3"}
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))
        monkeypatch.setattr(
            pw.os, "readlink", lambda path: victims.get(path.split("/")[2], "")
        )
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: False)
        # 100 really reads the tty; 101 merely shares the device (not reading).
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: pid == 100)
        assert pw.foreign_tty_readers("/dev/pts/3", getpid=lambda: 999) == [100]

    def test_unreadable_stack_keeps_candidate(self, monkeypatch):
        # Conservative fallback: when the kernel stack is unavailable (no
        # CAP_SYS_ADMIN on a hardened host) we cannot prove the process is NOT
        # reading, so keep it. Detection must not silently disappear.
        import flagscale_agent.react.prompt_watchdog as pw

        victims = {"100": "/dev/pts/3"}
        monkeypatch.setattr(pw.os, "listdir", lambda p: list(victims))
        monkeypatch.setattr(
            pw.os, "readlink", lambda path: victims.get(path.split("/")[2], "")
        )
        monkeypatch.setattr(pw, "_is_ancestor", lambda pid, me: False)
        monkeypatch.setattr(pw, "_blocked_in_tty_read", lambda pid: None)
        assert pw.foreign_tty_readers("/dev/pts/3", getpid=lambda: 999) == [100]

    def test_blocked_in_tty_read_classifies_stack(self, monkeypatch):
        import flagscale_agent.react.prompt_watchdog as pw

        class _Fh:
            def __init__(self, body): self._body = body
            def read(self): return self._body
            def __enter__(self): return self
            def __exit__(self, *a): return False

        real_open = open

        def fake_open(path, *a, **k):
            if path == "/proc/4242/stack":
                return _Fh("[<0>] wait_woken\n[<0>] n_tty_read+0x5d3\n")
            if path == "/proc/4243/stack":
                return _Fh("[<0>] hrtimer_nanosleep+0x99\n")
            if path == "/proc/4244/stack":
                return _Fh("")
            raise FileNotFoundError(path)

        monkeypatch.setattr(pw, "open", fake_open, raising=False)
        import builtins
        monkeypatch.setattr(builtins, "open", fake_open)
        assert pw._blocked_in_tty_read(4242) is True
        assert pw._blocked_in_tty_read(4243) is False
        assert pw._blocked_in_tty_read(4244) is None
        assert pw._blocked_in_tty_read(9999) is None

    def test_fallback_syscall_when_stack_unreadable(self, monkeypatch):
        # Non-root host: /proc/<pid>/stack is blank. Must NOT lose the fix —
        # fall back to /proc/<pid>/syscall (same-uid readable).
        import flagscale_agent.react.prompt_watchdog as pw
        import builtins

        bodies = {
            "/proc/10/syscall": "0 0x0 0x7ff 0x2000 0x1 0x2 0x3 0x4 0x5",  # read(fd0)
            "/proc/11/syscall": "230 0x0 0x0 0x7ff 0x1 0x2 0x3 0x4 0x5",   # nanosleep
            "/proc/12/syscall": "0 0x3 0x7ff 0x2000 0x1 0x2 0x3 0x4 0x5",   # read(other fd)
        }

        class _Fh:
            def __init__(self, b): self._b = b
            def read(self): return self._b
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_open(path, *a, **k):
            if path.startswith("/proc/") and path.endswith("/stack"):
                return _Fh("")  # blank stack -> permission-denied simulation
            if path in bodies:
                return _Fh(bodies[path])
            raise FileNotFoundError(path)

        monkeypatch.setattr(builtins, "open", fake_open)
        monkeypatch.setattr(pw.platform, "machine", lambda: "x86_64")
        assert pw._blocked_in_tty_read(10) is True   # read on fd0 -> reading
        assert pw._blocked_in_tty_read(11) is False  # nanosleep -> not reading
        assert pw._blocked_in_tty_read(12) is False  # read on fd3 -> not fd0

    def test_fallback_unknown_on_exotic_arch(self, monkeypatch):
        # Syscall numbers are arch-specific; on an unknown arch stay conservative.
        import flagscale_agent.react.prompt_watchdog as pw
        import builtins

        class _Fh:
            def __init__(self, b): self._b = b
            def read(self): return self._b
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_open(path, *a, **k):
            if path.endswith("/stack"):
                return _Fh("")
            raise FileNotFoundError(path)

        monkeypatch.setattr(builtins, "open", fake_open)
        monkeypatch.setattr(pw.platform, "machine", lambda: "riscv64")
        assert pw._blocked_in_tty_read(10) is None



class TestAcceptInFlightWedge:
    """The wedge class the input signals are structurally blind to.

    The keystroke was read *and dispatched*: the kernel buffer is empty and
    prompt_toolkit's queues are empty, so ``select`` and ``pending_probe`` both
    report nothing, yet ``prompt()`` never returns because the accept handler
    is blocked. This is the 2026-12-08 shape (a synchronous history write on a
    wedged network filesystem), and before ``submit_probe`` existed the
    watchdog stayed silent for it forever.
    """

    @staticmethod
    def _wd(clock, stuck_for, trace=None, logger=None, pending=False):
        return PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=lambda r, w, x, t: ([], [], []) if not pending else ([r[0]], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            submit_probe=lambda: stuck_for[0],
            trace=trace,
            logger=logger,
        )

    def test_fires_when_accept_never_returns(self):
        clock = FakeClock()
        stuck_for = [0.0]
        wd = self._wd(clock, stuck_for)
        clock.advance(1)
        assert wd.tick() is None  # nothing in flight yet
        stuck_for[0] = 50.0  # accept has been blocked 50s > 45s threshold
        clock.advance(1)
        assert wd.tick() == "stuck_submit"

    def test_fires_once_not_every_tick(self):
        clock = FakeClock()
        stuck_for = [50.0]
        wd = self._wd(clock, stuck_for)
        clock.advance(1)
        assert wd.tick() == "stuck_submit"
        clock.advance(1)
        assert wd.tick() is None

    def test_silent_below_threshold(self):
        clock = FakeClock()
        stuck_for = [44.0]
        wd = self._wd(clock, stuck_for)
        clock.advance(1)
        assert wd.tick() is None

    def test_healthy_never_fires(self):
        # A healthy accept completes in milliseconds: the probe returns 0.0 on
        # the next tick. Must never be reported as wedged.
        clock = FakeClock()
        stuck_for = [0.0]
        wd = self._wd(clock, stuck_for)
        for _ in range(200):
            clock.advance(5)
            assert wd.tick() is None

    def test_rearms_after_accept_completes(self):
        clock = FakeClock()
        stuck_for = [50.0]
        wd = self._wd(clock, stuck_for)
        clock.advance(1)
        assert wd.tick() == "stuck_submit"
        stuck_for[0] = 0.0  # it finally returned
        clock.advance(1)
        assert wd.tick() is None
        stuck_for[0] = 50.0  # a second, independent wedge
        clock.advance(1)
        assert wd.tick() == "stuck_submit"


class TestDurableTrace:
    """The on-screen channel dies exactly when it is needed.

    ``display.warn`` renders through prompt_toolkit, which is the machinery
    that breaks in a prompt wedge — so the trace file is the only durable
    record. These tests pin both halves: events reach the trace, and the
    periodic heartbeat reaches the trace *without* painting on the live prompt.
    """

    def test_heartbeat_writes_at_interval(self):
        clock = FakeClock()
        lines = []
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            select_fn=lambda r, w, x, t: ([], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            trace=lines.append,
            trace_interval=30.0,
        )
        wd.tick()  # first tick traces immediately
        assert len(lines) == 1
        assert "alive at prompt" in lines[0]
        clock.advance(10)
        wd.tick()
        assert len(lines) == 1  # throttled
        clock.advance(21)
        wd.tick()
        assert len(lines) == 2  # interval elapsed

    def test_heartbeat_never_paints_on_screen(self):
        # A heartbeat every 30s printed into the prompt line would be noise on
        # a healthy terminal — trace only.
        clock = FakeClock()
        screen = []
        lines = []
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            select_fn=lambda r, w, x, t: ([], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            trace=lines.append,
            logger=screen.append,
            trace_interval=30.0,
        )
        for _ in range(10):
            clock.advance(30)
            wd.tick()
        assert len(lines) >= 5
        assert screen == []

    def test_escalations_are_traced(self):
        # An escalation the user never sees is the failure this fixes: SIGWINCH
        # and SIGINT must leave a durable line even when the screen is dead.
        clock = FakeClock()
        lines = []
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=lambda r, w, x, t: ([r[0]], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            trace=lines.append,
            trace_interval=10_000.0,  # keep heartbeats out of the way
        )
        clock.advance(1)
        wd.tick()
        clock.advance(60)
        assert wd.tick() == "winch"
        clock.advance(15)
        assert wd.tick() == "sigint"
        joined = "\n".join(lines)
        assert "SIGWINCH" in joined
        assert "SIGINT" in joined


class TestCookedTtyWedge:
    """The fourth wedge class: the tty was left in canonical mode.

    Reproduced 2026-12-08 on a *live* prompt. With the terminal back in
    canonical mode a typed line plus Enter delivers nothing — a canonical line
    is released only when NL arrives, and raw mode leaves ICRNL off, so the
    Enter key's CR never terminates it — while ``select`` and the
    prompt_toolkit backlog both stay empty, because the kernel counts only
    whole lines. Restoring raw mode on the same prompt delivered the buffered
    line in well under a second.

    So the repair is the inverse of the cause (re-enter raw mode, keeping
    whatever the user already typed), not a signal; escalation to
    SIGWINCH/SIGINT is only for a tty that refuses to stay raw.
    """

    @staticmethod
    def _wd(clock, mode, heal=(True,), at_prompt=True, trace=None):
        """Watchdog with a mutable tty-mode cell and a recording heal hook."""
        calls = []
        kills = []
        state = {"mode": mode}

        def _probe():
            return state["mode"]

        def _heal():
            calls.append(clock.t)
            healed = heal[min(len(calls) - 1, len(heal) - 1)]
            if healed:
                state["mode"] = "raw"
            return healed

        wd = PromptWatchdog(
            is_at_prompt=lambda: at_prompt,
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            raw_grace=5.0,
            select_fn=lambda r, w, x, t: ([], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: kills.append(sig),
            getpid=lambda: 999,
            tty_mode_probe=_probe,
            on_cooked_tty=_heal,
            trace=trace,
            logger=lambda m: None,
        )
        return wd, calls, kills

    def test_heals_a_cooked_tty(self):
        clock = FakeClock()
        wd, calls, kills = self._wd(clock, "cooked")
        assert wd.tick() is None  # inside the raw-grace window
        assert calls == []
        clock.advance(6)
        assert wd.tick() == "tty_raw"
        assert calls == [6.0]
        assert kills == []
        # Healed: the tty reads raw on the next tick and nothing escalates.
        clock.advance(6)
        assert wd.tick() is None
        assert calls == [6.0]
        assert kills == []

    def test_healthy_raw_never_fires(self):
        clock = FakeClock()
        wd, calls, kills = self._wd(clock, "raw")
        for _ in range(200):
            clock.advance(5)
            assert wd.tick() is None
        assert calls == []
        assert kills == []

    def test_escalates_only_when_the_tty_stays_cooked(self):
        clock = FakeClock()
        wd, calls, kills = self._wd(clock, "cooked", heal=(False,))
        assert wd.tick() is None  # first observation starts the grace window
        clock.advance(6)
        assert wd.tick() is None  # heal attempted, reported but not believed
        assert calls == [6.0]
        clock.advance(1)
        assert wd.tick() is None  # still inside the winch grace
        clock.advance(14)  # 15s after the heal attempt
        assert wd.tick() == "winch"
        clock.advance(1)
        assert wd.tick() is None
        clock.advance(14)  # 30s after the heal attempt
        assert wd.tick() == "sigint"
        assert kills == [signal.SIGWINCH, signal.SIGINT]

    def test_heal_fires_only_once_per_wedge(self):
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, "cooked", heal=(False,))
        assert wd.tick() is None  # first observation starts the grace window
        clock.advance(6)
        assert wd.tick() is None
        for _ in range(5):
            clock.advance(1)
            wd.tick()
        assert calls == [6.0]

    def test_rearms_after_recovering(self):
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, "cooked")
        assert wd.tick() is None  # first observation starts the grace window
        clock.advance(6)
        assert wd.tick() == "tty_raw"
        clock.advance(1)
        assert wd.tick() is None  # raw observed: the wedge state is cleared
        # A second, independent cooked episode must heal again rather than
        # stay silent behind the first one's ``_fired_raw`` flag.
        wd._tty_mode_probe = lambda: "cooked"
        assert wd.tick() is None  # the new episode's grace window starts here
        clock.advance(6)
        assert wd.tick() == "tty_raw"
        assert len(calls) == 2

    def test_not_at_prompt_never_heals(self):
        clock = FakeClock()
        wd, calls, kills = self._wd(clock, "cooked", at_prompt=False)
        clock.advance(120)
        assert wd.tick() is None
        assert calls == []
        assert kills == []

    def test_probe_failure_is_ignored(self):
        values = []

        def _boom():
            raise OSError("tcgetattr failed")

        clock = FakeClock()
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            select_fn=lambda r, w, x, t: ([], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: values.append(sig),
            getpid=lambda: 999,
            tty_mode_probe=_boom,
            on_cooked_tty=lambda: True,
            logger=lambda m: None,
        )
        clock.advance(120)
        assert wd.tick() is None
        assert values == []

    def test_unwired_probe_is_inert(self):
        clock = FakeClock()
        wd = PromptWatchdog(
            is_at_prompt=lambda: True,
            fd=0,
            threshold=60.0,
            select_fn=lambda r, w, x, t: ([], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            logger=lambda m: None,
        )
        assert wd._tty_mode() is None
        clock.advance(120)
        assert wd.tick() is None

    def test_heartbeat_reports_the_tty_mode(self):
        clock = FakeClock()
        lines = []
        wd, _, _ = self._wd(clock, "cooked", trace=lines.append)
        clock.advance(1)
        wd.tick()
        assert any("tty=cooked" in line for line in lines), lines


class TestRawModeRestore:
    """The repair itself, on a real pty — no mocks.

    The kernel's line discipline is the mechanism under test: a typed line in
    canonical mode is queued but invisible to ``select`` (which is exactly why
    the older probes reported a dead prompt as healthy), and the repair must
    both flip the flag and *release that buffered line*, because "typing works
    again" is what the operator actually experiences.
    """

    def test_non_tty_is_unknowable_and_unfixable(self):
        r, w = os.pipe()
        try:
            assert tty_mode(w) is None
            assert force_raw_mode(w) is False
        finally:
            os.close(r)
            os.close(w)

    def test_mode_reads_cooked_then_raw(self):
        master, slave = os.openpty()
        try:
            attrs = termios.tcgetattr(slave)
            attrs[3] |= termios.ICANON | termios.ECHO | termios.ISIG
            termios.tcsetattr(slave, termios.TCSANOW, attrs)
            assert tty_mode(slave) == "cooked"
            assert force_raw_mode(slave) is True
            assert tty_mode(slave) == "raw"
            lflag = termios.tcgetattr(slave)[3]
            assert not lflag & (termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)
        finally:
            os.close(slave)
            os.close(master)

    def test_repair_restores_the_iflag_patch_too(self):
        """Restoring lflag alone is not the mode the prompt set.

        ``prompt_toolkit``'s ``raw_mode`` patches **two** words
        (``input/vt100.py``): ``_patch_lflag`` clears ECHO|ICANON|IEXTEN|ISIG
        and ``_patch_iflag`` clears IXON|IXOFF|ICRNL|INLCR|IGNCR. A heal that
        fixes only lflag leaves ICRNL on, so the operator's Enter (CR) reaches
        the prompt rewritten as NL — a different byte than the terminal sent,
        invisible to any check that only reads lflag. Both halves are asserted
        here, plus the delivered byte.
        """
        master, slave = os.openpty()
        try:
            attrs = termios.tcgetattr(slave)
            attrs[3] |= termios.ICANON
            attrs[0] |= termios.ICRNL | termios.IXON | termios.INLCR | termios.IGNCR
            termios.tcsetattr(slave, termios.TCSANOW, attrs)
            assert bool(termios.tcgetattr(slave)[0] & termios.ICRNL)  # precondition
            assert force_raw_mode(slave) is True
            iflag = termios.tcgetattr(slave)[0]
            assert not iflag & (
                termios.IXON
                | termios.IXOFF
                | termios.ICRNL
                | termios.INLCR
                | termios.IGNCR
            ), hex(iflag)
            os.write(master, b"hi\r")
            assert select.select([slave], [], [], 2.0)[0] == [slave]
            assert os.read(slave, 100) == b"hi\r"  # CR not translated to NL
        finally:
            os.close(slave)
            os.close(master)

    def test_cooked_hides_a_typed_line_and_the_fix_releases_it(self):
        master, slave = os.openpty()
        try:
            attrs = termios.tcgetattr(slave)
            attrs[3] |= termios.ICANON
            termios.tcsetattr(slave, termios.TCSANOW, attrs)
            os.write(master, b"hello")  # the operator types, without Enter
            assert select.select([slave], [], [], 0.2)[0] == []  # the wedge
            assert force_raw_mode(slave) is True
            assert select.select([slave], [], [], 2.0)[0] == [slave]
            assert os.read(slave, 100) == b"hello"
        finally:
            os.close(slave)
            os.close(master)

    def test_restore_is_a_no_op_when_already_raw(self):
        master, slave = os.openpty()
        try:
            tty.setraw(slave)
            assert tty_mode(slave) == "raw"
            assert force_raw_mode(slave) is True
            assert tty_mode(slave) == "raw"
        finally:
            os.close(slave)
            os.close(master)


class TestInvisibleBacklogLdiscReset:
    """The fifth wedge class: input accepted by the tty but never reported.

    Measured on 2026-12-10 in a live agent pane: ``tmux send-keys`` bytes were
    accepted by the pty, yet ``select``/``epoll`` on fd0 reported idle forever
    and ``read(0, ...)`` was never entered — so every earlier stage of this
    watchdog legitimately saw a healthy prompt while the user could not type.
    Nothing was lost: a large burst flushed the backlog. The state that goes
    wrong lives inside N_TTY, so closing and reopening the discipline
    (``TIOCSETD`` n_null -> N_TTY) is the repair, and a state reset — not a
    signal — is the only thing that keeps the session alive.

    These tests use a **real pty** for the ioctl path: the kernel's own line
    discipline is the mechanism under test, and a mock would agree with any
    wrong constant.
    """

    def _wd(
        self,
        clock,
        *,
        idle=1800.0,
        at_prompt=True,
        readable=False,
        heal=(True,),
        wire=True,
        trace=None,
        ldisc_probe=None,
    ):
        """Watchdog with a recording reset hook and an inert input fd."""
        calls = []
        state = {"at_prompt": at_prompt, "readable": readable}

        def _hook():
            calls.append(clock.t)
            return heal[min(len(calls) - 1, len(heal) - 1)]

        kw = dict(
            is_at_prompt=lambda: state["at_prompt"],
            fd=0,
            threshold=60.0,
            winch_grace=15.0,
            ldisc_idle=idle,
            select_fn=lambda r, w, x, t: ([0] if state["readable"] else [], [], []),
            monotonic=clock,
            kill_fn=lambda pid, sig: None,
            getpid=lambda: 999,
            trace=trace,
            logger=lambda m: None,
        )
        if wire:
            kw["on_ldisc_reset"] = _hook
        if ldisc_probe is not None:
            kw["ldisc_probe"] = ldisc_probe
        return PromptWatchdog(**kw), calls, state

    # ── the mechanism itself, on a real pty ──────────────────────────────────
    def test_ldisc_reads_n_tty_on_a_real_pty(self):
        master, slave = os.openpty()
        try:
            assert ldisc(slave) == 0
        finally:
            os.close(slave)
            os.close(master)

    def test_non_tty_has_no_line_discipline_and_cannot_be_reset(self):
        r, w = os.pipe()
        try:
            assert ldisc(w) is None
            assert reset_line_discipline(w) is False
        finally:
            os.close(r)
            os.close(w)

    def test_reset_leaves_the_pty_on_n_tty(self):
        master, slave = os.openpty()
        try:
            assert reset_line_discipline(slave) is True
            assert ldisc(slave) == 0
        finally:
            os.close(slave)
            os.close(master)

    def test_failed_readback_is_reported_and_n_tty_is_still_restored(self, monkeypatch):
        """A reset that cannot confirm N_TTY must say so — and must not strand it.

        ``reset_line_discipline`` returns True only after reading the discipline
        back. Here the read-back is forced to disagree; the failure must be
        reported, and the ``finally`` must still have put N_TTY back, checked
        with the kernel's own ioctl rather than the patched helper.
        """
        import fcntl
        import struct

        master, slave = os.openpty()
        try:
            monkeypatch.setattr(pw, "ldisc", lambda fd=0: pw._n_null_disc())
            assert reset_line_discipline(slave) is False
            current = struct.unpack(
                "i", fcntl.ioctl(slave, termios.TIOCGETD, struct.pack("i", 0))
            )[0]
            assert current == 0
        finally:
            os.close(slave)
            os.close(master)

    def test_n_null_number_is_read_from_the_kernel_not_assumed(self):
        assert pw._n_null_disc() == 27
        assert pw.ldisc(0) in (0, None)

    # ── the preventive hook in tick() ────────────────────────────────────────
    def test_idle_prompt_resets_the_line_discipline_once(self):
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, idle=1800.0)
        assert wd.tick() is None  # starts the idle clock
        clock.advance(1700.0)
        assert wd.tick() is None  # still inside ldisc_idle
        assert calls == []
        clock.advance(200.0)
        assert wd.tick() == "ldisc_reset"
        assert calls == [1900.0]
        # Not repeated on the very next tick: the clock restarted.
        clock.advance(2.0)
        assert wd.tick() is None
        assert calls == [1900.0]

    def test_reset_repeats_only_after_another_full_idle_period(self):
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, idle=1800.0)
        wd.tick()
        clock.advance(1801.0)
        assert wd.tick() == "ldisc_reset"
        clock.advance(1801.0)
        assert wd.tick() == "ldisc_reset"
        assert calls == [1801.0, 3602.0]

    def test_pending_input_never_triggers_the_reset(self):
        """A keystroke in flight is exactly what must not be thrown away."""
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, idle=1800.0, readable=True)
        for _ in range(5):
            clock.advance(600.0)
            assert wd.tick() != "ldisc_reset"
        assert calls == []

    def test_a_turn_in_flight_restarts_the_idle_clock(self):
        clock = FakeClock()
        wd, calls, state = self._wd(clock, idle=1800.0)
        wd.tick()
        clock.advance(1700.0)
        # The user submits and the model takes 10 minutes.
        state["at_prompt"] = False
        assert wd.tick() is None
        clock.advance(600.0)
        assert wd.tick() is None
        assert calls == []
        # Back at the prompt: the clock starts over, so no immediate reset.
        state["at_prompt"] = True
        assert wd.tick() is None
        clock.advance(1700.0)
        assert wd.tick() is None
        assert calls == []
        clock.advance(200.0)
        assert wd.tick() == "ldisc_reset"
        assert len(calls) == 1

    def test_unwired_hook_keeps_the_old_behaviour(self):
        clock = FakeClock()
        wd, calls, _ = self._wd(clock, idle=1.0, wire=False)
        for _ in range(10):
            clock.advance(1000.0)
            assert wd.tick() is None
        assert calls == []

    def test_failed_reset_is_traced_and_not_reported_as_healed(self):
        clock = FakeClock()
        lines = []
        wd, calls, _ = self._wd(clock, idle=10.0, heal=(False,), trace=lines.append)
        wd.tick()
        clock.advance(11.0)
        assert wd.tick() is None
        assert len(calls) == 1
        joined = "\n".join(lines)
        assert "FAILED verification" in joined
        assert "re-initialised" in joined

    def test_heartbeat_records_the_line_discipline(self):
        clock = FakeClock()
        lines = []
        wd, _, _ = self._wd(
            clock, idle=10.0, wire=False, trace=lines.append, ldisc_probe=lambda: 0
        )
        wd.tick()
        assert any("ldisc=0" in line for line in lines), lines

    def test_heartbeat_omits_ldisc_when_unwired(self):
        clock = FakeClock()
        lines = []
        wd, _, _ = self._wd(clock, idle=10.0, wire=False, trace=lines.append)
        wd.tick()
        assert lines and not any("ldisc=" in line for line in lines), lines
