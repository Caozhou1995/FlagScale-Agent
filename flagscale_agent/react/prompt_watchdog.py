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

"""Watchdog for a wedged interactive prompt.

Long interactive sessions occasionally end up sitting at the prompt (``>``)
while the input loop no longer consumes keystrokes: the process is alive and
the pane still renders, but typing does nothing (``tmux send-keys`` is
ignored). From the outside this looks like a frozen terminal; from the inside
the ``prompt_toolkit`` event loop is wedged on its input fd (observed as a
main thread parked in ``ep_poll`` with bytes available on the tty that were
never read).

This watchdog runs on a daemon thread and watches for exactly that condition:
input is waiting but unconsumed while a prompt is supposed to be showing, and
that state persists for ``threshold`` seconds. "Waiting" is detected two ways,
OR-ed: bytes still readable on stdin (the kernel-buffer wedge), and a
non-empty userspace backlog via an injected ``pending_probe`` (the second wedge
class, where prompt_toolkit's reader thread already consumed the keystroke — so
``select`` on the fd is blind to it — yet the loop stalled before dispatching
it). On detection it first nudges the terminal with ``SIGWINCH`` (a cheap,
harmless re-arm); if the input is *still* unconsumed after ``winch_grace`` more
seconds it escalates to ``SIGINT``, which breaks the wedged ``prompt()`` so the
REPL can rebuild a fresh :class:`PromptSession` and accept input again.

Properties that make this safe:
  * It never fires during a turn (guarded by ``is_at_prompt``), so a long
    model call or tool run cannot trip it.
  * It never steals input: it only *queries* readability with ``select``;
    ``prompt_toolkit`` performs the actual read. When the loop is healthy it
    consumes each keystroke immediately, so the pending window resets and the
    watchdog stays silent.
  * All effects are injectable, so the decision logic is unit-testable without
    a real tty (see ``tests/test_prompt_watchdog.py``).
"""

import os
import platform
import select
import signal
import threading
import time


def tty_mode(fd=0):
    """Return ``"cooked"`` if ``fd`` is in canonical mode, ``"raw"`` if not.

    A live ``prompt_toolkit`` prompt holds its terminal in raw mode; that is
    what makes a keystroke available to ``read`` the instant it is typed. If
    something puts the tty back into canonical mode the prompt goes deaf while
    every other signal stays quiet: a canonical line is released only when NL
    arrives, and raw mode leaves ICRNL off, so the Enter key's CR never
    terminates the line — the bytes wait in the kernel's line buffer, where
    ``select`` does not count a partial line as readable. ``None`` means "not
    a tty, or unreadable", so a broken query can never trip the watchdog.
    """
    try:
        import termios

        if not os.isatty(fd):
            return None
        lflag = termios.tcgetattr(fd)[3]
    except Exception:
        return None
    return "cooked" if (lflag & termios.ICANON) else "raw"


def force_raw_mode(fd=0):
    """Put ``fd`` back into the raw mode a live prompt requires.

    The repair is the inverse of the cause, not a signal: leaving canonical
    mode releases whatever the user already typed instead of discarding it (a
    SIGINT would throw the half-written line away), and the prompt's own reader
    then consumes those bytes as if they had just arrived. ``TCSADRAIN``
    deliberately — not ``TCSAFLUSH``, which would discard exactly the buffered
    line this exists to rescue. Returns ``True`` only when a read-back confirms
    canonical mode is off.
    """
    try:
        import termios

        if not os.isatty(fd):
            return False
        attrs = termios.tcgetattr(fd)
        # Mirror prompt_toolkit's own ``raw_mode`` patch exactly
        # (``prompt_toolkit/input/vt100.py``: ``_patch_lflag`` clears
        # ECHO|ICANON|IEXTEN|ISIG, ``_patch_iflag`` clears
        # IXON|IXOFF|ICRNL|INLCR|IGNCR, then VMIN=1). Restoring less than that
        # is NOT the mode the prompt set: leaving ICRNL on rewrites Enter's CR
        # to NL, and leaving ICANON on is the wedge itself.
        attrs[0] &= ~(
            termios.IXON
            | termios.IXOFF
            | termios.ICRNL
            | termios.INLCR
            | termios.IGNCR
        )
        attrs[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)
        attrs[6][termios.VMIN] = 1
        termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
        return not (termios.tcgetattr(fd)[3] & termios.ICANON)
    except Exception:
        return False


# ── the fifth wedge class: an *invisible* input backlog ──────────────────────
#
# Reproduced live on 2026-12-10 (pane ``caozhou``, pid 3320081, /dev/pts/7).
# Symptom: the prompt is up, the process is idle in ``ep_poll``, its selector
# really does poll fd0 (``fdinfo`` shows ``tfd: 0 events: 0x19``), the tty is
# raw (ICANON/ECHO/ISIG off, VMIN=1) — and a keystroke does nothing at all.
#
# Measured with ``strace -f -e read,epoll_wait -p <pid>`` while injecting bytes
# through ``tmux send-keys -l``:
#
#   * 1 byte, 8 bytes, even a paste -> ``read(0, …)`` NEVER happens, and
#     ``epoll_wait`` returns 0 forever. The kernel never marks fd0 readable.
#   * 500 bytes  -> ``read(0, "WWW…", 1024) = 274`` (short read!), pane repaints.
#   * 3x1200 bytes -> ``= 922 / 911 / 979``, each partial, each painted.
#
# So bytes ARE reaching the line discipline, but small deliveries never become
# "readable" and never wake the reader. Every detector in this module is blind
# to it by construction: ``select`` sees nothing (nothing is *reported*
# readable), prompt_toolkit's userspace queues are empty (nothing was read),
# the tty is raw (not cooked), and no foreign process holds the fd. That is why
# 7820 heartbeat lines over two days recorded zero events while the user could
# not type: the watchdog was healthy and the prompt was dead.
#
# Control experiment that cleared tmux: a fresh pane running a raw reader
# received the *same* ``send-keys`` 8-byte payload in one ``read`` immediately.
# Killing the residual-state hypotheses one by one: ``tcflush(TCIFLUSH)`` did
# nothing (not an uncommitted canonical backlog); ``TIOCGETD`` was 0 / N_TTY
# (not a packet-mode or foreign ldisc); SIGWINCH did nothing.
#
# The repair that DID work, verified by the only test that can turn red — a
# single injected byte read back out of the prompt:
#
#   set the line discipline to n_null, then back to N_TTY  -> a 1-byte write
#   is readable immediately again.
#
# Closing and reopening N_TTY discards the ldisc's internal state (read/write
# head pointers, ``receive_room``, throttle flags, the read_wait wakeup), which
# is exactly the state that had gone wrong. It is a state reset, not a signal,
# so it keeps the session, the process and the conversation alive.
#
# Honest limits, so nobody mistakes this for a detector: a process CANNOT know
# its user typed, so this wedge is undetectable from inside — the only ground
# truth would be injecting bytes into our own input, which pollutes the user's
# line. What can be done is (a) repair it preventively at a moment when nothing
# can be lost (idle prompt, empty queues, see ``ldisc_idle``) and (b) leave a
# record. During the ~50 us window where the ldisc is detached a keystroke that
# happens to land exactly there is dropped; at one reset per idle period that
# exposure is a few milliseconds per day, against an outage measured in hours.

N_NULL_FALLBACK = 27


def _n_null_disc(default=N_NULL_FALLBACK):
    """Return the kernel's ``n_null`` line-discipline number.

    Read from ``/proc/tty/ldiscs`` rather than hard-coded, so a kernel that
    numbers it differently still gets a real reset; 27 is the Linux default and
    the fallback when the file is unreadable.
    """
    try:
        with open("/proc/tty/ldiscs", "r") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2 and parts[0] == "n_null":
                    return int(parts[1])
    except Exception:
        pass
    return default


def ldisc(fd=0):
    """Return ``fd``'s line-discipline number (0 = N_TTY), or ``None``."""
    try:
        import fcntl
        import struct
        import termios

        if not os.isatty(fd):
            return None
        buf = fcntl.ioctl(fd, termios.TIOCGETD, struct.pack("i", 0))
        return struct.unpack("i", buf)[0]
    except Exception:
        return None


def reset_line_discipline(fd=0):
    """Re-initialise ``fd``'s line discipline: N_TTY -> n_null -> N_TTY.

    This is the repair for the invisible-backlog wedge documented above: N_TTY
    keeps per-tty state that, once corrupted, accepts bytes without ever marking
    the fd readable. Detaching the discipline and re-attaching it throws that
    state away; the prompt's own reader then sees new keystrokes again.

    Returns ``True`` only when a read-back confirms N_TTY is reinstalled.
    ``finally`` guarantees the tty is put back even if the detach half fails —
    leaving a live prompt on ``n_null`` would discard its output, which is worse
    than the wedge being repaired.
    """
    try:
        import fcntl
        import struct
        import termios

        if not os.isatty(fd):
            return False

        def _set(num):
            fcntl.ioctl(fd, termios.TIOCSETD, struct.pack("i", num))

        try:
            _set(_n_null_disc())
        finally:
            _set(0)
        return ldisc(fd) == 0
    except Exception:
        return False


class PromptWatchdog:
    """Detects an interactive prompt whose input loop has stopped consuming
    keystrokes, and escalates (SIGWINCH -> SIGINT) to unstick it."""

    def __init__(
        self,
        is_at_prompt,
        on_sigint=None,
        fd=None,
        *,
        pending_probe=None,
        tty_reader_probe=None,
        on_tty_reader=None,
        tty_mode_probe=None,
        on_cooked_tty=None,
        submit_probe=None,
        submit_threshold=45.0,
        raw_grace=5.0,
        ldisc_probe=None,
        on_ldisc_reset=None,
        ldisc_idle=1800.0,
        trace=None,
        trace_interval=30.0,
        interval=2.0,
        threshold=60.0,
        winch_grace=15.0,
        select_fn=select.select,
        monotonic=time.monotonic,
        kill_fn=os.kill,
        getpid=os.getpid,
        logger=None,
    ):
        self._is_at_prompt = is_at_prompt
        self._on_sigint = on_sigint
        self._pending_probe = pending_probe
        self._tty_reader_probe = tty_reader_probe
        self._on_tty_reader = on_tty_reader
        self._tty_mode_probe = tty_mode_probe
        self._on_cooked_tty = on_cooked_tty
        self._raw_grace = raw_grace
        self._ldisc_probe = ldisc_probe
        self._on_ldisc_reset = on_ldisc_reset
        self._ldisc_idle = ldisc_idle
        self._submit_probe = submit_probe
        self._submit_threshold = submit_threshold
        self._trace = trace
        self._trace_interval = trace_interval
        self._fd = fd if fd is not None else self._default_fd()
        self._interval = interval
        self._threshold = threshold
        self._winch_grace = winch_grace
        self._select = select_fn
        self._monotonic = monotonic
        self._kill = kill_fn
        self._getpid = getpid
        self._logger = logger or (lambda msg: None)
        self._pending_since = None
        self._nudged_at = None
        self._fired_winch = False
        self._fired_sigint = False
        self._reader_since = None
        self._fired_reader = False
        self._fired_submit = False
        self._cooked_since = None
        self._fired_raw = False
        self._idle_since = None
        self._ldisc_at = None
        self._last_trace = None
        self._thread = None

    # ── durability ───────────────────────────────────────────────────────────
    #
    # ``logger`` (the on-screen channel) is useless exactly when it matters
    # most: while the prompt loop is wedged, prompt_toolkit's renderer is the
    # thing that is broken, so a ``display.warn`` line is never painted. The
    # 2026-12-08 incident ran five hours with *no* record of whether the
    # watchdog was even alive. ``trace`` is the durable channel: a plain
    # append to a file, independent of the rendering path, so the state at the
    # moment of a wedge survives it.

    def _emit(self, msg):
        """Record ``msg`` on the durable trace channel and the screen logger."""
        if self._trace is not None:
            try:
                self._trace(msg)
            except Exception:
                pass
        try:
            self._logger(msg)
        except Exception:
            pass

    def _submit_stuck_seconds(self):
        """Seconds an ``accept`` has been in flight, or 0.0 when none is.

        Covers the wedge class the two input signals are structurally blind
        to: the keystroke was read *and* dispatched, the Enter binding ran
        ``buffer.validate_and_handle()``, and the accept handler has not
        returned since — typically blocked in a synchronous write on a wedged
        network filesystem. Nothing is left in the kernel buffer or in
        prompt_toolkit's queues, so ``select`` and ``pending_probe`` both read
        empty and the watchdog stays silent forever.
        """
        if self._submit_probe is None:
            return 0.0
        try:
            return float(self._submit_probe() or 0.0)
        except Exception:
            return 0.0

    @staticmethod
    def _default_fd():
        try:
            import sys

            return sys.stdin.fileno()
        except Exception:
            return None

    def _input_pending(self) -> bool:
        """True iff input is known to be waiting but not consumed.

        Two independent signals, OR-ed:

        * **Kernel bytes** — ``select([fd])`` reports the tty readable. Covers
          the classic wedge where bytes sit in the kernel buffer and the loop
          never reads them.
        * **Userspace backlog** — ``pending_probe()`` reports keys that were
          *already read off the fd* but not yet processed (prompt_toolkit's
          ``KeyProcessor.input_queue`` / ``Vt100Input._buffer``). Covers the
          second wedge class where the reader thread consumed the keystroke, so
          the fd is no longer readable, yet the application stalled before
          dispatching it — the exact case ``select`` alone is blind to.
        """
        if self._fd is not None:
            try:
                r, _, _ = self._select([self._fd], [], [], 0)
                if r:
                    return True
            except Exception:
                pass
        if self._pending_probe is not None:
            try:
                if self._pending_probe():
                    return True
            except Exception:
                pass
        return False

    def _foreign_reader_present(self) -> bool:
        """True iff a foreign process is draining our terminal's input.

        Third wedge class: another process in this terminal's foreground
        process group holds the tty as stdin and reads it, so every keystroke
        is consumed *before* prompt_toolkit's selector ever sees fd0 ready.
        ``select(fd)`` reports nothing (the bytes are gone) and the userspace
        backlog is empty (we never got them), so both signals above are blind.
        A shell child launched without ``stdin=DEVNULL`` — e.g. a stranded
        ``head -1`` — is the classic culprit.

        The injected ``tty_reader_probe`` decides this (see
        :func:`foreign_tty_readers`); any exception is swallowed so a probe
        failure can never trip the watchdog.
        """
        if self._tty_reader_probe is None:
            return False
        try:
            return bool(self._tty_reader_probe())
        except Exception:
            return False

    def _tty_mode(self):
        """Return ``"cooked"`` when the tty is in canonical mode, else ``"raw"``.

        A prompt_toolkit prompt holds the terminal in raw mode; anything that
        flips ICANON back on silently swallows keystrokes (see the Stage 0.75
        comment in :meth:`tick`). ``None`` means "not measurable here" — the
        probe is absent or failed — so a broken probe can never trip the
        watchdog.
        """
        if self._tty_mode_probe is None:
            return None
        try:
            return self._tty_mode_probe()
        except Exception:
            return None

    def _ldisc(self):
        """Return the tty's line-discipline number, or ``None`` when unknown.

        Purely observational: this feeds the heartbeat trace so the next
        incident can state what the discipline was *before* anyone touched it.
        ``None`` means "not measurable here" — absent probe or failed probe —
        so a broken probe can never trip the watchdog.
        """
        if self._ldisc_probe is None:
            return None
        try:
            return self._ldisc_probe()
        except Exception:
            return None

    def _heartbeat(self, now):
        """Periodically record that the watchdog is alive and what it sees.

        The 2026-12-08 outage produced no evidence that the watchdog existed at
        all — the state had to be reconstructed from ``/proc``. One line every
        ``trace_interval`` seconds while a prompt is showing makes the next
        incident a two-minute read: it says the watcher is running, that a
        prompt is up, and whether either input signal had content.
        """
        if self._trace is None:
            return
        if self._last_trace is not None and (now - self._last_trace) < self._trace_interval:
            return
        self._last_trace = now
        try:
            # Trace only — a heartbeat must never paint on the live prompt.
            # ``ldisc`` is recorded because the invisible-backlog wedge leaves no
            # other trace: a future incident can then say whether the tty was
            # still on N_TTY (expected) when input stopped being reported.
            self._trace(
                "prompt watchdog: alive at prompt "
                f"(input_pending={self._input_pending()}, "
                f"submit_in_flight={self._submit_stuck_seconds():.1f}s, "
                f"tty={self._tty_mode()}"
                + (f", ldisc={self._ldisc()}" if self._ldisc_probe is not None else "")
                + ")"
            )
        except Exception:
            pass

    def tick(self):
        """Run one evaluation.

        Returns the action taken: ``None``, ``"winch"``, ``"sigint"`` or
        ``"tty_reader"``. Kept side-effect-injectable so tests can drive it
        deterministically.
        """
        # Only act while we believe a prompt is showing.
        if not self._is_at_prompt():
            self._reset()
            # A turn in flight is not "idle at the prompt": restart the slow
            # idle clock so the line-discipline reset below cannot fire the
            # instant a long turn returns.
            self._idle_since = None
            return None

        now = self._monotonic()
        self._heartbeat(now)

        # Stage 0 — root-cause recovery. If a foreign process is draining our
        # tty, no amount of SIGWINCH/SIGINT to *this* process helps: the thief
        # keeps eating the keystrokes. Detect that reader and, once it has
        # persisted past the threshold, reap it. This is checked FIRST because
        # it removes the cause rather than the symptom, and because while a
        # thief is active the two input signals below are structurally blind.
        if self._foreign_reader_present():
            if self._reader_since is None:
                self._reader_since = now
                return None
            if not self._fired_reader and (now - self._reader_since) >= self._threshold:
                self._fired_reader = True
                if self._on_tty_reader is not None:
                    try:
                        self._on_tty_reader()
                    except Exception:
                        pass
                self._emit(
                    "prompt watchdog: foreign process has held the tty as stdin "
                    f"for {now - self._reader_since:.0f}s — reaping it to recover "
                    "prompt input"
                )
                return "tty_reader"
            return None
        # No foreign reader: clear its persistence timer and fall through to the
        # (symptom-level) input-pending checks.
        self._reader_since = None
        self._fired_reader = False

        # Stage 0.5 — the accept-in-flight wedge. Structurally invisible to
        # every signal above: the keystroke was read *and* dispatched, so the
        # kernel buffer and prompt_toolkit's queues are both empty, yet
        # ``prompt()`` never returns because the accept handler is blocked
        # (typically a synchronous history write on a wedged network
        # filesystem — ``ofs_tjobq_timedwait_locked`` on 2026-12-08). Signals
        # cannot break an uninterruptible filesystem wait, so this stage
        # records the state instead of escalating: the durable trace is the
        # recovery aid, and a loud screen warning tells the user why typing
        # died. Checked before the input signals because those read empty here.
        stuck = self._submit_stuck_seconds()
        if stuck >= self._submit_threshold:
            self._idle_since = None
            if not self._fired_submit:
                self._fired_submit = True
                self._emit(
                    "prompt watchdog: WEDGED IN ACCEPT — a submitted line has "
                    f"been in flight for {stuck:.0f}s (threshold "
                    f"{self._submit_threshold:.0f}s). Keys are consumed and "
                    "dispatched but prompt() never returned, so keystrokes now "
                    "do nothing. SIGINT cannot break a blocked filesystem "
                    "write; restart the process if this does not clear."
                )
                return "stuck_submit"
            return None
        self._fired_submit = False

        # Stage 0.75 — the cooked-tty wedge (fourth class, reproduced
        # 2026-12-08). While a prompt is showing, prompt_toolkit guarantees the
        # terminal is in raw mode; that is what makes a keystroke available to
        # ``read`` immediately. If something puts the tty back into *canonical*
        # mode, every signal above goes blind at once: a canonical line is only
        # delivered once NEWLINE arrives, and raw mode leaves ICRNL off, so the
        # Enter key (CR) never terminates the line — the bytes sit in the
        # kernel's line buffer, ``select`` reports nothing (partial lines are
        # invisible to it), prompt_toolkit's userspace queues stay empty, and the
        # prompt is dead until the tty is raw again. Measured on a live prompt:
        # cooked -> "type + Enter" delivered nothing for 3s; restoring raw
        # delivered the buffered line in under a second.
        #
        # The fix is the cause's inverse, not a signal: re-enter raw mode on the
        # tty. This is attempted first because it is cheap, non-destructive and
        # keeps the user's already-typed line (a SIGINT would discard it). Only
        # if the terminal will not stay raw do the SIGWINCH/SIGINT stages run.
        if self._tty_mode() == "cooked":
            if self._cooked_since is None:
                self._cooked_since = now
            held = now - self._cooked_since
            if not self._fired_raw:
                if held < self._raw_grace:
                    return None
                self._fired_raw = True
                self._nudged_at = now
                healed = False
                if self._on_cooked_tty is not None:
                    try:
                        healed = bool(self._on_cooked_tty())
                    except Exception:
                        healed = False
                self._emit(
                    "prompt watchdog: WEDGED IN COOKED MODE — the tty is in "
                    f"canonical mode while a prompt is showing (held {held:.0f}s), "
                    "so keystrokes cannot be delivered (a canonical line ends "
                    "only on NL and raw mode leaves ICRNL off). "
                    + (
                        "Re-entered raw mode on the tty."
                        if healed
                        else "Raw-mode re-entry FAILED — escalating."
                    )
                )
                return "tty_raw" if healed else None
            # Heal attempted: escalate only if the tty is *still* cooked.
            if not self._fired_winch and (now - self._nudged_at) >= self._winch_grace:
                self._fired_winch = True
                self._kill(self._getpid(), signal.SIGWINCH)
                self._emit(
                    "prompt watchdog: tty still cooked after raw-mode re-entry — "
                    "sent SIGWINCH to re-arm"
                )
                return "winch"
            if (
                self._fired_winch
                and not self._fired_sigint
                and (now - self._nudged_at) >= 2 * self._winch_grace
            ):
                self._fired_sigint = True
                if self._on_sigint is not None:
                    try:
                        self._on_sigint()
                    except Exception:
                        pass
                self._kill(self._getpid(), signal.SIGINT)
                self._emit(
                    "prompt watchdog: tty could not be held in raw mode — sent "
                    "SIGINT to break the wedged prompt and rebuild the session"
                )
                return "sigint"
            return None
        self._cooked_since = None
        self._fired_raw = False

        if not self._input_pending():
            # Healthy: nothing waiting, or the loop already consumed it.
            self._reset()
            return self._reinit_ldisc_while_idle(now)

        # Input is waiting: the slow idle clock restarts, and the preventive
        # line-discipline reset below must not fire on top of live keystrokes.
        self._idle_since = None

        if self._pending_since is None:
            self._pending_since = now
            return None

        # Stage 1 — gentle re-arm. Some prompt_toolkit wedges (e.g. after a
        # terminal resize desync) clear on a fresh SIGWINCH.
        if not self._fired_winch and (now - self._pending_since) >= self._threshold:
            self._fired_winch = True
            self._nudged_at = now
            self._kill(self._getpid(), signal.SIGWINCH)
            self._emit(
                "prompt watchdog: stdin readable but unconsumed for "
                f"{now - self._pending_since:.0f}s — sent SIGWINCH to re-arm"
            )
            return "winch"

        # Stage 2 — escalate. The nudge did not help, so break the wedged
        # prompt(); the REPL catches KeyboardInterrupt and rebuilds.
        if (
            self._fired_winch
            and not self._fired_sigint
            and self._nudged_at is not None
            and (now - self._nudged_at) >= self._winch_grace
        ):
            self._fired_sigint = True
            if self._on_sigint is not None:
                try:
                    self._on_sigint()
                except Exception:
                    pass
            self._kill(self._getpid(), signal.SIGINT)
            self._emit(
                "prompt watchdog: input still unconsumed — sent SIGINT to break "
                "the wedged prompt and rebuild the session"
            )
            return "sigint"

        return None

    def _reinit_ldisc_while_idle(self, now):
        """Preventive repair for the *invisible* input backlog (fifth class).

        The wedge documented above ``ldisc()`` cannot be *detected* from inside
        the process: the kernel simply stops reporting fd0 readable, so every
        signal in :meth:`tick` legitimately reads "idle". What can be done is to
        clear the state that goes wrong before it can strand the user, at a
        moment when nothing can be lost — the prompt is up, no keystroke is
        queued in the kernel or in prompt_toolkit, and no submit is in flight.

        Cost and risk are bounded by ``ldisc_idle``: the reset detaches the line
        discipline for a few microseconds, so a keystroke landing exactly in that
        window would be dropped once per idle period (seconds of exposure per
        day) against an outage that was measured in hours.

        Returns ``"ldisc_reset"`` when a reset actually ran, else ``None``, so a
        caller can trace it. Nothing happens unless ``on_ldisc_reset`` is wired
        — the deliberate default, so every existing caller keeps its behaviour.
        """
        if self._on_ldisc_reset is None:
            return None
        if self._idle_since is None:
            self._idle_since = now
            return None
        base = self._idle_since
        if self._ldisc_at is not None and self._ldisc_at > base:
            base = self._ldisc_at
        if (now - base) < self._ldisc_idle:
            return None
        self._ldisc_at = now
        healed = False
        try:
            healed = bool(self._on_ldisc_reset())
        except Exception:
            healed = False
        self._emit(
            "prompt watchdog: idle at the prompt for "
            f"{now - self._idle_since:.0f}s with nothing queued — re-initialised "
            "the tty line discipline to clear a possible invisible input "
            "backlog (N_TTY "
            + ("restored, verified" if healed else "re-entry FAILED verification")
            + ")"
        )
        return "ldisc_reset" if healed else None

    def _reset(self):
        self._pending_since = None
        self._nudged_at = None
        self._fired_winch = False
        self._fired_sigint = False
        self._reader_since = None
        self._fired_reader = False
        self._cooked_since = None
        self._fired_raw = False

    def _loop(self):
        while True:
            time.sleep(self._interval)
            try:
                self.tick()
            except Exception:
                pass

    def start(self):
        """Start the background watcher (idempotent)."""
        if (
            self._fd is None
            and self._pending_probe is None
            and self._tty_reader_probe is None
            and self._tty_mode_probe is None
            and self._on_ldisc_reset is None
        ) or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="prompt-watchdog"
        )
        self._thread.start()


def _read_fd_link(pid, fd=0):
    """Return the target of ``/proc/<pid>/fd/<fd>`` or ``None``."""
    try:
        return os.readlink(f"/proc/{pid}/fd/{fd}")
    except Exception:
        return None


def _our_tty_path(fd=0):
    """Return the device path of our own stdin if it is a tty, else ``None``."""
    try:
        return os.ttyname(fd)
    except Exception:
        return None


def _blocked_in_tty_read(pid):
    """Return whether ``pid`` is *actually* blocked reading its terminal.

    Holding fd 0 equal to our tty device is **not** the same as reading it:
    ``tmux attach``, an ``ssh`` client, a sibling shell, ``docker-init`` or a
    mere ``sleep`` can all keep our device open on stdin while never calling
    ``read(2)`` — they share the device but compete for nothing. Treating a
    shared device as a thief is what reaped innocent processes on an idle
    terminal.

    The kernel stack is the honest signal: only a task sitting inside the tty
    line discipline's read path shows ``n_tty_read`` in ``/proc/<pid>/stack``.
    (``/proc/<pid>/wchan`` is unreliable here — a blocked ``head`` reports
    ``wait_woken``, not ``n_tty_read``.)

    Returns ``True`` (reading), ``False`` (not reading), or ``None`` when the
    signal is UNAVAILABLE — ``/proc/<pid>/stack`` needs CAP_SYS_ADMIN and is
    blank in some containers. Callers must treat ``None`` conservatively, i.e.
    as "cannot prove it is *not* reading".

    When the stack is unavailable we fall back to ``/proc/<pid>/syscall``
    (world-readable for a same-uid process): a task blocked in ``read(2)`` on
    fd 0 is reported as syscall nr ``0`` with first arg ``0x0``. The fd-0 test
    is what keeps this honest — a ``head`` blocked reading a *pipe* also shows
    ``read``, but on a different fd. Syscall numbers are architecture-specific,
    so this leg only applies on x86_64/aarch64 (whose ``read`` == 0); on any
    other arch we stay ``None`` rather than guess. If ``syscall`` still says
    nothing conclusive we return ``None``.
    """
    try:
        with open(f"/proc/{pid}/stack") as fh:
            stack = fh.read()
        if stack:
            return "n_tty_read" in stack
    except Exception:
        pass
    # Stack unavailable (no CAP_SYS_ADMIN) — try the same-uid syscall view.
    machine = platform.machine()
    if machine in ("x86_64", "amd64", "aarch64", "arm64"):
        try:
            with open(f"/proc/{pid}/syscall") as fh:
                fields = fh.read().split()
        except Exception:
            return None
        if not fields:
            return None
        # fields = [nr, arg0, arg1, ...]; read(2)==0, fd must be 0.
        if fields[0] != "0":
            return False
        return len(fields) > 1 and fields[1] == "0x0"
    return None


def foreign_tty_readers(tty_path=None, *, getpid=os.getpid, our_fd=0):
    """Return PIDs of foreign processes draining **our** terminal's stdin.

    A "foreign tty reader" is a process OTHER than ourselves whose stdin
    (fd 0) is *the very same terminal device we read from*. Such a process,
    left running while we sit at the prompt, competes with us for every
    keystroke and can drain input before ``prompt_toolkit`` sees it — the
    third wedge class this watchdog defends against.

    Scoping is essential and deliberately narrow. ``tty_path`` defaults to
    the device behind our own stdin (``our_fd``); a process is reported only
    when its stdin points at exactly that device. We NEVER scan the host for
    "any process reading a tty": on a shared machine that would flag every
    other user's shell and turn recovery into a host-wide process massacre.
    If our own stdin is not a tty, there is nothing to protect — return [].

    ``tty_path`` may be passed explicitly for tests; passing an empty string
    is treated the same as ``None`` (derive our own device).
    """
    me = getpid()
    if tty_path is None or tty_path == "":
        tty_path = _our_tty_path(our_fd)
        if tty_path is None:
            return []
    found = []
    try:
        entries = os.listdir("/proc")
    except Exception:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == me:
            continue
        target = _read_fd_link(pid, 0)
        if target != tty_path:
            continue
        # Skip our own ancestors (shell, tmux, init) — they legitimately share
        # the tty but are not competing thieves.
        if _is_ancestor(pid, me):
            continue
        # Sharing our tty device (fd0 == tty_path) is necessary but NOT
        # sufficient: tmux/ssh/sibling shells/docker-init keep the same device
        # open on stdin while never reading it. Only flag a process the kernel
        # proves is blocked in the tty read path. ``None`` (stack unreadable,
        # e.g. no CAP_SYS_ADMIN) is treated leniently — keep the candidate so a
        # hardened host does not lose detection.
        if _blocked_in_tty_read(pid) is False:
            continue
        found.append(pid)
    return found


def _is_ancestor(pid, me):
    """True iff ``pid`` is an ancestor of ``me`` (walk /proc PPid chain)."""
    cur = me
    seen = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur == pid:
            return True
        try:
            with open(f"/proc/{cur}/status") as fh:
                ppid = 0
                for line in fh:
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                        break
        except Exception:
            return False
        cur = ppid
    return False


def reap_tty_readers(tty_path=None, *, kill_fn=os.kill, getpid=os.getpid, logger=None):
    """SIGKILL every foreign process draining our terminal's stdin.

    Returns the list of PIDs that were signalled. Best-effort: each kill is
    wrapped so one failure cannot abort the sweep.
    """
    victims = foreign_tty_readers(tty_path, getpid=getpid)
    killed = []
    for pid in victims:
        try:
            kill_fn(pid, signal.SIGKILL)
            killed.append(pid)
        except Exception:
            pass
    if killed and logger is not None:
        try:
            logger(f"prompt watchdog: reaped tty-reading processes {killed}")
        except Exception:
            pass
    return killed
