#!/usr/bin/env python3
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
"""Re-open a wedged terminal's line discipline — the manual escape hatch.

Symptom this fixes: an interactive agent session is alive and still renders,
but typing does nothing and the pane never reacts. Measured on 2026-12-10: the
pty accepted the bytes (a large burst flushed them out and painted), yet
``select``/``epoll`` on the app's stdin never reported readable and
``read(0, ...)`` was never entered — so the app cannot detect the condition and
every in-process watchdog legitimately sees an idle prompt. The corrupted state
lives inside N_TTY, which is why no signal helps.

The repair is a state reset, not a signal: detach the line discipline
(``TIOCSETD`` to ``n_null``) and re-attach ``N_TTY``. That discards N_TTY's
read/write head, ``receive_room``, throttle flags and read-wait queue. The
session, the process and the conversation all survive.

Usage::

    python3 scripts/unstick_tty.py                 # this terminal (fd 0)
    python3 scripts/unstick_tty.py --pid 12345     # another process's stdin
    python3 scripts/unstick_tty.py --pid 12345 --dry-run

Safety: the fd is opened ``O_RDWR | O_NOCTTY`` and never read from, so the
operator's keystrokes are not stolen and this process does not become the
terminal's controlling owner. ``finally`` re-attaches N_TTY even if the detach
half throws, because leaving a live prompt on ``n_null`` would discard its
output — worse than the wedge being repaired.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import struct
import sys
import termios

N_TTY = 0
N_NULL_FALLBACK = 27


def n_null_disc(default: int = N_NULL_FALLBACK) -> int:
    """Return the kernel's ``n_null`` discipline number.

    Read from ``/proc/tty/ldiscs`` instead of assuming 27; a kernel that
    numbers it differently still gets a real reset.
    """
    try:
        with open("/proc/tty/ldiscs", "r") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2 and parts[0] == "n_null":
                    return int(parts[1])
    except OSError:
        pass
    return default


def _get_disc(fd: int):
    try:
        buf = fcntl.ioctl(fd, termios.TIOCGETD, struct.pack("i", 0))
        return struct.unpack("i", buf)[0]
    except OSError as exc:
        return f"ERR:{exc}"


def _set_disc(fd: int, num: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSETD, struct.pack("i", num))


def reset_disc(fd: int) -> bool:
    """n_null -> N_TTY on ``fd``; True only when the read-back confirms it."""
    try:
        _set_disc(fd, n_null_disc())
    finally:
        _set_disc(fd, N_TTY)
    return _get_disc(fd) == N_TTY


def _target_path(pid, fd_num: int):
    """Resolve ``pid``'s fd to an openable path (never to a fresh pty clone).

    ``/proc/<pid>/fd/<n>`` is a magic link to the *file* the process holds, so
    opening it reaches the same tty object even from a different mount
    namespace. ``os.ttyname`` would also work here but is wrong in the common
    case where the caller and the target see different ``/dev/pts`` roots.
    """
    if pid is None:
        return f"/dev/fd/{fd_num}", os.ttyname(fd_num)
    link = f"/proc/{pid}/fd/{fd_num}"
    return link, os.readlink(link)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pid", type=int, help="target process (default: this one)")
    ap.add_argument("--fd", type=int, default=0, help="target fd (default: 0)")
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    ap.add_argument(
        "--no-repaint",
        action="store_true",
        help="do not send SIGWINCH to the target afterwards",
    )
    args = ap.parse_args(argv)

    try:
        open_path, tty_path = _target_path(args.pid, args.fd)
    except OSError as exc:
        print(f"cannot resolve the target tty: {exc}")
        return 2

    try:
        fd = os.open(open_path, os.O_RDWR | os.O_NOCTTY)
    except OSError as exc:
        print(f"cannot open {open_path}: {exc}")
        return 2

    try:
        if not os.isatty(fd):
            print(f"{tty_path} is not a terminal — there is no line discipline to reset")
            return 2
        before = _get_disc(fd)
        print(f"target tty: {tty_path}")
        print(f"ldisc before: {before}")
        if before == N_TTY and args.dry_run:
            print("dry run — nothing changed")
            return 0
        ok = reset_disc(fd)
        after = _get_disc(fd)
        print(f"ldisc after : {after}")
        print(f"reset {'OK' if ok else 'FAILED — N_TTY was not confirmed'}")
        if ok and args.pid is not None and not args.no_repaint:
            # A repaint may have been swallowed while the discipline was
            # detached; ask for one. Failure here is cosmetic only.
            try:
                os.kill(args.pid, signal.SIGWINCH)
                print("sent SIGWINCH for a repaint")
            except OSError as exc:
                print(f"repaint signal failed (harmless): {exc}")
        if ok:
            print("type a character in that pane to confirm — it should echo.")
        return 0 if ok else 1
    finally:
        os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
