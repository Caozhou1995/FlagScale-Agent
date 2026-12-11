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

"""Display utilities for agent interactive output."""

import os
import re
import sys
import threading
import time


# ── Thread-safe stdout ─────────────────────────────────────────────────

_stdout_lock = threading.Lock()


def _print(*args, **kwargs):
    """Thread-safe print."""
    with _stdout_lock:
        print(*args, **kwargs)


def _write(text):
    """Thread-safe sys.stdout.write + flush."""
    with _stdout_lock:
        sys.stdout.write(text)
        sys.stdout.flush()


# Completion sentinels the kernel gates on. They must NOT be streamed to the
# terminal as the model types them, because the completion gate runs only after
# the full response is received — streaming the raw token makes a *blocked*
# completion appear on screen with authority ("[TASK_COMPLETE]" then a 🚫 block),
# looking as if the gate fired after the fact. The kernel prints the authoritative
# marker itself, only once completion is actually accepted.
COMPLETION_SENTINELS = ("[TASK_COMPLETE]", "[NEED_USER_INPUT]")

# Models sometimes wrap the sentinel in markdown bold ("**[NEED_USER_INPUT]**").
# Every consumer must accept the decorated form, and the stripper must remove
# the decorations too — otherwise `****` leaks onto the screen (the two pairs
# of asterisks left behind by a bare-marker-only strip) and the strict
# endswith() checks reject the signal, forcing endless "no stop signal" retries.
_DECORATION_RE = r"[*_]{0,2}"

_SENTINEL_TAIL_RE = re.compile(
    r"(?:" + _DECORATION_RE + r"\[(?:TASK_COMPLETE|NEED_USER_INPUT)\]"
    + _DECORATION_RE + r")\s*$"
)

# Strip pattern for the stripper: decorated-or-bare sentinel anywhere in the
# buffer, decorations included, so `**[NEED_USER_INPUT]**` disappears whole.
_SENTINEL_STRIP_RE = re.compile(
    _DECORATION_RE + r"\[(?:TASK_COMPLETE|NEED_USER_INPUT)\]" + _DECORATION_RE
)

# Decoration prefixes that may open a decorated sentinel (held back mid-stream).
# The empty prefix keeps the ORIGINAL bare-sentinel hold; the decorated forms
# cover bold ("**"/"__") and italic ("*"/"_"). The double-char opening spans
# two deltas in streaming, so both must be held.
_DECORATION_PRE = ("", "*", "**", "_", "__")

# Residue consisting only of decoration chars — the orphaned closing bold left
# after a sentinel strip; dropped at flush time instead of leaking to screen.
_DECORATION_ONLY_RE = re.compile(r"[*_]{1,4}")


def trailing_sentinel(text):
    """Return the completion sentinel terminating *text*, or None.

    Tolerant trailing match: accepts the bare marker and the markdown-decorated
    forms ("**[NEED_USER_INPUT]**", "__[TASK_COMPLETE]__"), optionally followed
    by trailing whitespace. Returns the BARE sentinel name so all downstream
    readers compare against a single canonical value.
    """
    if not text:
        return None
    m = _SENTINEL_TAIL_RE.search(text)
    if not m:
        return None
    for s in COMPLETION_SENTINELS:
        if s in m.group(0):
            return s
    return None


def has_override_completion(text):
    """True if *text* carries the override form: a [TASK_COMPLETE] marker
    (bare or decorated) followed by an inline ``_override_reason:`` line.

    The override form has text AFTER the marker, so trailing_sentinel() does
    not see it; this is the second completion shape the kernel gate accepts.
    """
    if not text:
        return False
    return re.search(
        _DECORATION_RE + r"\[TASK_COMPLETE\]" + _DECORATION_RE
        + r"\s*\n?_override_reason\s*[:=]",
        text,
    ) is not None


class SentinelStripper:
    """Streaming filter that removes completion sentinels from displayed text.

    Handles sentinels split across arbitrary stream-delta boundaries by holding
    back only the trailing substring that could still be the start of a sentinel.
    The RAW text is kept by the caller (content_parts) for the kernel's gate;
    this only affects what reaches the screen.
    """

    def __init__(self, sentinels=COMPLETION_SENTINELS):
        self._sentinels = tuple(sentinels)
        self._buf = ""

    @staticmethod
    def _held_suffix_len(buf, sentinels):
        """Longest k such that buf[-k:] is a proper prefix of some sentinel.

        Decoration-aware: a trailing run of 1-2 markdown chars (* or _) may be
        the OPENING bold/italic of a decorated sentinel ("**[TASK_COMPLETE]**")
        completing in the next delta, so it must be held back too — otherwise
        the decoration is emitted, the sentinel is stripped later, and the
        orphaned decorations leak onto the screen as `****`.
        """
        best = 0
        for s in sentinels:
            for pre in _DECORATION_PRE:
                head = pre + s
                maxk = min(len(buf), len(head) - 1)
                for k in range(maxk, 0, -1):
                    if head.startswith(buf[-k:]):
                        if k > best:
                            best = k
                        break
        return best

    def feed(self, text):
        """Consume a text delta; return the portion safe to display now."""
        self._buf += text
        self._buf = _SENTINEL_STRIP_RE.sub("", self._buf)
        hold = self._held_suffix_len(self._buf, self._sentinels)
        emit = self._buf[:len(self._buf) - hold] if hold else self._buf
        self._buf = self._buf[len(self._buf) - hold:] if hold else ""
        return emit

    def flush(self):
        """Return any residual buffered text at end of stream.

        A leftover here is normally a partial that never completed into a
        sentinel (e.g. a truncated stream), so it is genuine text and should
        be shown. The one exception: a bare 1-2 char decoration run ("**")
        that was held as a potential sentinel prefix but never completed —
        after a stripped sentinel this is its orphaned closing bold, and
        displaying it is exactly the `****` leak. Drop decoration-only
        residue; a genuine trailing "**" (unclosed markdown) is cosmetic and
        acceptable to lose at terminator time.
        """
        out, self._buf = self._buf, ""
        if _DECORATION_ONLY_RE.fullmatch(out):
            return ""
        return out


def _enable_windows_ansi() -> bool:
    """Enable ANSI escape processing on Windows via SetConsoleMode.

    Returns True if ANSI is supported/enabled, False otherwise.
    Only has effect on Windows; no-op on other platforms.
    """
    import sys as _sys
    if _sys.platform != "win32":
        return True
    try:
        import ctypes
        import ctypes.wintypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # Get handle to stdout
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        if handle == -1:
            return False
        # Get current console mode
        mode = ctypes.wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True  # already enabled
        new_mode = mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING
        return bool(kernel32.SetConsoleMode(handle, new_mode))
    except Exception:
        return False


# Try to enable ANSI on Windows at import time
_WINDOWS_ANSI_ENABLED = _enable_windows_ansi()


def _use_color():
    import sys as _sys
    if os.environ.get("NO_COLOR") is not None:
        return False
    if not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
        return False
    if _sys.platform == "win32":
        return _WINDOWS_ANSI_ENABLED
    return True


def _c(code, text):
    if _use_color():
        return f"\033[{code}m{text}\033[0m"
    return text


def _c256(n, text):
    """256-color foreground."""
    if _use_color():
        return f"\033[38;5;{n}m{text}\033[0m"
    return text


def dim(text):
    return _c256(245, text)


def green(text):
    return _c256(114, text)


def yellow(text):
    return _c256(214, text)


def cyan(text):
    return _c256(80, text)


def red(text):
    return _c256(203, text)


def bold(text):
    return _c("1", text)


def magenta(text):
    return _c256(141, text)


def blue(text):
    return _c256(117, text)


def _term_width():
    """Get terminal width, default 120."""
    try:
        return os.get_terminal_size().columns
    except (AttributeError, ValueError, OSError):
        return 120


def _char_width(c):
    """Terminal display width of a single character."""
    import unicodedata
    w = unicodedata.east_asian_width(c)
    return 2 if w in ('W', 'F') else 1


def _visible_width(text):
    """Display width of text excluding ANSI escape sequences."""
    plain = re.sub(r"\033\[[0-9;]*m", "", text)
    return sum(_char_width(c) for c in plain)


def _truncate_to_width(text, max_width):
    """Truncate text so display width fits within max_width, preserving ANSI codes."""
    if _visible_width(text) <= max_width:
        return text
    # Walk through text keeping ANSI sequences intact
    width = 0
    result = []
    i = 0
    while i < len(text):
        # Skip ANSI escape sequences (don't count toward width)
        if text[i] == '\033' and i + 1 < len(text) and text[i + 1] == '[':
            j = i + 2
            while j < len(text) and text[j] not in 'mGHJK':
                j += 1
            result.append(text[i:j + 1])
            i = j + 1
            continue
        cw = _char_width(text[i])
        if width + cw > max_width - 3:
            break
        result.append(text[i])
        width += cw
        i += 1
    return ''.join(result) + "...\033[0m"


def _fmt_tokens(n):
    if n is None:
        return "?"
    if n >= 100000:
        return f"{n // 1000}k"
    if n >= 1000:
        return f"{n:,}"
    return str(n)


# ── Tool icons ──────────────────────────────────────────────────────────

_TOOL_ICONS = {
    "shell": "⚡",
    "write_file": "📝",
    "read_file": "📖",
    "edit_file": "✏️",
    "web_fetch": "🌐",
    "web_search": "🔍",
    "memory_write": "💾",
    "memory_read": "🧠",
    "plan_create": "📋",
    "plan_update": "📋",
    "plan_status": "📋",
    "flagscale_train_monitor": "🚂",
    "evict": "🗑️",
    "recall": "↩️",
    "shell_jobs": "🧵",
    # Knowledge / memory / planning surface
    "load_knowledge": "📚",
    "memory_list": "📇",
    "proposal": "💡",
    "recall_search": "🔎",
    "thinking_search": "📜",
    "inspect_checkpoint": "🧪",
    "hard_reset": "♻️",
    # Multi-agent / subagent delegation
    "spawn_worker": "🤖",
    "dispatch_many": "🚀",
    "poll_tasks": "📡",
    "report_result": "📤",
    "resume_child": "🔁",
}


def _tool_icon(name):
    return _TOOL_ICONS.get(name, "⚙️")


# ── Display policy (verbosity control) ─────────────────────────────────
# Module-level policy flags, synced once from AgentConfig by WorkerAgent
# construction. Defaults False = concise display (thinking CONTENT + soft
# advisory hidden); enabling the policy restores the pre-policy output.
# thinking: 💭 label + dim streamed thinking text (render-only — the model
#   still thinks; only the CONTENT display is suppressed). The ⏳ spinner
#   is the "thinking mode" busy indicator and is shown UNCONDITIONALLY —
#   it is NOT policy-controlled.
# guard advisory: soft 🛡 inject echoes. guard block: 🚫 "this tool did not run"
#   echoes. Both are POLICY-CONTROLLED so a terminal can stay quiet.
#   Guard ESCALATE (⚠️) is deliberately NOT policy-controlled: it is the
#   last-resort, non-overridable enforcement and remains part of the agent's
#   safety contract rather than decoration. Hiding any of these only mutes the
#   TERMINAL echo — the message still reaches the model in every case.

_show_thinking = False
_show_guard_advisory = False
_show_guard_block = False


def set_policy(show_thinking=None, show_guard_advisory=None,
               show_guard_block=None):
    """Set the display policy. None leaves the corresponding flag unchanged."""
    global _show_thinking, _show_guard_advisory, _show_guard_block
    if show_thinking is not None:
        _show_thinking = bool(show_thinking)
    if show_guard_advisory is not None:
        _show_guard_advisory = bool(show_guard_advisory)
    if show_guard_block is not None:
        _show_guard_block = bool(show_guard_block)


def thinking_enabled():
    return _show_thinking


def guard_advisory_enabled():
    return _show_guard_advisory


def guard_block_enabled():
    return _show_guard_block


# ── Spinner for long-running tools ──────────────────────────────────────

class _Spinner:
    """Inline spinner that updates on the same line."""
    _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, prefix=""):
        self._prefix = prefix
        self._stop = threading.Event()
        self._thread = None
        self._hint = ""
        self._hint_lock = threading.Lock()
        self._t0 = time.time()

    def set_hint(self, hint):
        """Update the hint text shown alongside the spinner."""
        with self._hint_lock:
            self._hint = hint

    def start(self):
        if not _use_color():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        i = 0
        while not self._stop.is_set():
            elapsed = time.time() - self._t0
            frame = self._FRAMES[i % len(self._FRAMES)]
            with self._hint_lock:
                hint = self._hint
            parts = [f"  {dim(frame)}"]
            if self._prefix:
                parts.append(f" {dim(self._prefix)}")
            parts.append(f" {dim(f'{elapsed:.0f}s')}")
            if hint:
                parts.append(f" {dim(hint)}")
            line = _truncate_to_width("".join(parts), _term_width())
            with _stdout_lock:
                sys.stdout.write(f"\r\033[K{line}")
                sys.stdout.flush()
            i += 1
            self._stop.wait(0.1)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        with _stdout_lock:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()


_active_spinner = None
_poll_anim = None


def _stop_all_spinners():
    """Tear down EVERY live animated display — the single collection point.

    Any spinner whose animation thread writes to stdout must be cancelled here
    so that a caller which forgets to pair start with a matching done/clear
    (turn_summary, interrupted, goodbye, a stream that yielded zero events)
    never leaves an orphan daemon thread interleaving stdout writes. New
    spinners must register their global HERE, not in an ad-hoc local cancel.
    """
    global _active_spinner, _parallel_display, _poll_anim, _thinking_anim
    if _active_spinner:
        _active_spinner.stop()
        _active_spinner = None
    if _parallel_display:
        _parallel_display.finish()
        _parallel_display = None
    if _poll_anim:
        _poll_anim.stop()
        _poll_anim = None
    if _thinking_anim:
        _thinking_anim.cancel()
        _thinking_anim = None


# ── Paste display ──────────────────────────────────────────────────────

def pasted_input(text: str):
    """Display a multi-line pasted input in collapsed form.

    Shows first line, a "... (N lines)" indicator, and last line.
    Uses terminal scroll region awareness to handle long pastes.
    """
    lines = text.splitlines()
    if len(lines) <= 3:
        return  # Short enough, prompt_toolkit already echoed it
    # Get terminal height to cap how many lines we can erase
    try:
        term_height = os.get_terminal_size().lines
    except (AttributeError, ValueError, OSError):
        term_height = 24
    # We can only erase lines still visible in the terminal (not scrolled off)
    erase_count = min(len(lines) - 1, term_height - 2)
    for _ in range(erase_count):
        sys.stdout.write("\033[A\033[2K")
    sys.stdout.flush()
    first = lines[0]
    last = lines[-1]
    _print(f"  {first}")
    _print(dim(f"  ... ({len(lines)} lines)"))
    _print(f"  {last}")


# ── Banner ──────────────────────────────────────────────────────────────

def banner(provider, model, context_window=None, extra_lines=None):
    from flagscale_agent import __version__

    # ASCII logo
    logo = [
        " _____ _             ____            _           _                    _   ",
        "|  ___| | __ _  __ _/ ___|  ___ __ _| | ___     / \\   __ _  ___ _ __ | |_ ",
        "| |_  | |/ _` |/ _` \\___ \\ / __/ _` | |/ _ \\   / _ \\ / _` |/ _ \\ '_ \\| __|",
        "|  _| | | (_| | (_| |___) | (_| (_| | |  __/  / ___ \\ (_| |  __/ | | | |_ ",
        "|_|   |_|\\__,_|\\__, |____/ \\___\\__,_|_|\\___| /_/   \\_\\__, |\\___|_| |_|\\__|",
        "               |___/                                 |___/                  ",
    ]
    for line in logo:
        _print(cyan(line))
    _print()

    title = f"FlagScale Agent v{__version__}"
    ctx_str = f" | Context: {context_window // 1000}k" if context_window else ""
    info = f"Provider: {provider} | Model: {model}{ctx_str}"
    cmds = "Commands: /resume  /reload  /session  /quit"
    lines = [info, cmds]
    if extra_lines:
        lines.extend(extra_lines)
    width = max(len(title), *(len(l) for l in lines)) + 4
    _print(cyan(f"╭─ {title} {'─' * (width - len(title) - 3)}╮"))
    for l in lines:
        _print(cyan(f"│  {l}{' ' * (width - len(l) - 2)}│"))
    _print(cyan(f"╰{'─' * width}╯"))
    _print()


# ── Thinking ────────────────────────────────────────────────────────────

_thinking_anim = None


class _ThinkingAnim:
    """Animated '⏳ Thinking...' indicator with cycling dots."""
    _DOTS = [".", "..", "..."]

    def __init__(self):
        self._stop = threading.Event()
        self._thread = None
        self._timestamp = time.strftime("%H:%M:%S")

    def start(self):
        self._thread = threading.Thread(target=self._animate, daemon=True)
        self._thread.start()

    def _animate(self):
        i = 0
        while not self._stop.is_set():
            dots = self._DOTS[i % len(self._DOTS)]
            line = f"[{self._timestamp}] ⏳ Thinking{dots}"
            with _stdout_lock:
                sys.stdout.write(f"\r\033[K{dim(line)}")
                sys.stdout.flush()
            i += 1
            self._stop.wait(0.4)

    def done(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        line = f"[{self._timestamp}] ⏳ Thinking ✓"
        with _stdout_lock:
            sys.stdout.write(f"\r\033[K{dim(line)}\n")
            sys.stdout.flush()

    def cancel(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        with _stdout_lock:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()


def thinking():
    """Start the ⏳ thinking spinner.

    The spinner is the "thinking mode" busy indicator and is shown
    UNCONDITIONALLY — it is called on every LLM call (kernel.py) so it marks
    that the model is working, independent of what is rendered. Only the
    reasoning CONTENT (the 💭 label and the dim streamed thinking text in
    agent.py) is gated by show_thinking. Spinner cleanup still runs via
    thinking_done/thinking_clear regardless.
    """
    global _thinking_anim
    _stop_all_spinners()  # cancels any prior _thinking_anim (now in teardown set)
    _thinking_anim = _ThinkingAnim()
    _thinking_anim.start()


def thinking_done():
    """Mark thinking as done — clear the line (info merged into llm_done)."""
    _stop_all_spinners()  # cancels the live _thinking_anim


def thinking_clear():
    """Cancel thinking — removes the line entirely. Alias for thinking_done."""
    thinking_done()



# ── LLM done ────────────────────────────────────────────────────────────

def llm_done(elapsed, input_tokens=None, output_tokens=None,
             cache_read_tokens=None, cache_creation_tokens=None,
             interrupted=False, usage_known=True):
    """Print the end-of-call row.

    ``interrupted`` marks a call whose stream broke and could not be retried
    into a clean finish; ``usage_known=False`` marks a call whose token
    accounting never arrived. Both are HONESTY flags, not decoration: the
    provider reports usage in the tail chunk of a COMPLETED stream only
    (openai_provider.py:219, anthropic_provider.py:1059), so an interrupted
    stream yields no usage at all. Printing that as "↑0 | ↓0" — which is what
    the row used to do, since a missing usage dict was coerced to 0 — tells the
    reader the step was free and healthy when the truth is "unknown" and
    "incomplete".
    """
    ts = time.strftime("%H:%M:%S")
    mark = yellow("⚠") if interrupted else green("✓")
    parts = [f"[{ts}]", mark, f"{elapsed:.1f}s"]
    if not usage_known:
        # Unknown is not zero: report it as unknown and say so, in the row.
        parts.append("↑?")
        parts.append("↓?")
        parts.append(yellow("usage unknown" if not interrupted else "interrupted"))
        _print(dim(" | ".join(parts)))
        return
    if input_tokens is not None:
        token_str = f"↑{_fmt_tokens(input_tokens)}"
        # Show cache breakdown when caching is active
        if cache_read_tokens or cache_creation_tokens:
            cache_parts = []
            if cache_read_tokens:
                cache_parts.append(f"cache:{_fmt_tokens(cache_read_tokens)}")
            if cache_creation_tokens:
                cache_parts.append(f"new:{_fmt_tokens(cache_creation_tokens)}")
            token_str += f"({'+'.join(cache_parts)})"
        parts.append(token_str)
    if output_tokens is not None:
        parts.append(f"↓{_fmt_tokens(output_tokens)}")
    if interrupted:
        parts.append(yellow("stream interrupted"))
    _print(dim(" | ".join(parts)))


# ── Tool start / done (compact single-line) ─────────────────────────────

# Track whether tool_start printed a newline (spinner) or stayed on same line
_tool_inline = False


def tool_start(name, args_summary=""):
    """Show tool invocation and start spinner for long-running tools."""
    global _active_spinner, _tool_inline
    icon = _tool_icon(name)
    label = f"  {icon} {name}"
    if args_summary:
        label += f" {args_summary}"
    # Display full label without truncation for reviewer visibility
    _print(dim(label), end="", flush=True)
    # shell always spins (blocks for the whole run). shell_jobs only spins on
    # 'wait', which blocks up to `timeout`s — list/poll/kill return instantly
    # and read better inline.
    spins = name == "shell" or (name == "shell_jobs" and args_summary.startswith("wait"))
    if spins:
        _active_spinner = _Spinner()
        _print()
        _active_spinner.start()
        _tool_inline = False
    else:
        _tool_inline = True


def tool_done(name, elapsed, detail="", error=False):
    """Show tool completion — inline if fast, new line if spinner was used."""
    global _active_spinner, _tool_inline
    if _active_spinner:
        _active_spinner.stop()
        _active_spinner = None
    if error:
        status = red(f"✖ {elapsed:.1f}s")
    elif elapsed > 5:
        status = yellow(f"✓ {elapsed:.1f}s")
    else:
        status = dim(f"✓ {elapsed:.1f}s")

    if _tool_inline:
        suffix = f" {status}"
        if detail:
            suffix += f" {dim(detail)}"
        _print(suffix)
    else:
        line = f"    {status}"
        if detail:
            line += f" {dim(detail)}"
        _print(line)
    _tool_inline = False


# ── Parallel tool display ──────────────────────────────────────────────

class _ParallelDisplay:
    """In-place updating display for parallel tool execution."""
    _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    _MAX_DISPLAY_LINES = 10  # Show at most this many tool lines

    def __init__(self, tool_summaries):
        """tool_summaries: list of (name, args_summary) tuples."""
        self._tools = tool_summaries
        self._n = len(tool_summaries)
        self._collapsed = self._n > self._MAX_DISPLAY_LINES
        self._display_n = min(self._n, self._MAX_DISPLAY_LINES)
        self._results = {}  # index -> (elapsed, error)
        self._hints = {}    # index -> hint text for running tools
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._frame = 0
        self._extra_lines = 0  # lines printed below display area

    def start(self):
        if not _use_color() or self._n == 0:
            for name, args in self._tools[:self._MAX_DISPLAY_LINES]:
                icon = _tool_icon(name)
                label = f"  {icon} {name}"
                if args:
                    label += f" {args}"
                _print(dim(label))
            if self._collapsed:
                _print(dim(f"  ... and {self._n - self._MAX_DISPLAY_LINES} more"))
            return
        # Print initial lines with pending indicator (capped)
        tw = _term_width()
        with _stdout_lock:
            for name, args in self._tools[:self._display_n]:
                icon = _tool_icon(name)
                label = f"{icon} {name}"
                if args:
                    label += f" {args}"
                frame = self._FRAMES[0]
                line = f"  {dim(label)} {dim(frame)}"
                sys.stdout.write(f"{_truncate_to_width(line, tw)}\n")
            if self._collapsed:
                sys.stdout.write(f"  {dim(f'... and {self._n - self._display_n} more')}\n")
            sys.stdout.flush()
        self._thread = threading.Thread(target=self._animate, daemon=True)
        self._thread.start()

    def mark_done(self, index, elapsed, error=False, detail=""):
        with self._lock:
            self._results[index] = (elapsed, error, detail)

    def _animate(self):
        while not self._stop.is_set():
            self._redraw()
            self._frame += 1
            self._stop.wait(0.5)

    def _redraw(self):
        # Skip in-place animation if ANSI cursor control is not available
        # (e.g. Windows CMD without virtual terminal processing enabled).
        if not _use_color():
            return
        with self._lock:
            results = dict(self._results)
            hints = dict(self._hints)
            extra = self._extra_lines
        tw = _term_width()
        # collapsed summary line counts as 1 extra display line
        display_lines = self._display_n + (1 if self._collapsed else 0)
        with _stdout_lock:
            total_up = display_lines + extra
            if total_up > 0:
                sys.stdout.write(f"\033[{total_up}A")
            for i in range(self._display_n):
                name, args = self._tools[i]
                icon = _tool_icon(name)
                label = f"{icon} {name}"
                if args:
                    label += f" {args}"
                if i in results:
                    elapsed, error, detail = results[i]
                    if error:
                        status = red(f"✖ {elapsed:.1f}s")
                    elif elapsed > 5:
                        status = yellow(f"✓ {elapsed:.1f}s")
                    else:
                        status = dim(f"✓ {elapsed:.1f}s")
                    line = f"  {label} {status}"
                    if detail:
                        line += f" {dim(detail)}"
                else:
                    frame = self._FRAMES[self._frame % len(self._FRAMES)]
                    hint = hints.get(i, "")
                    if hint:
                        line = f"  {dim(label)} {dim(frame)} {dim('🩺 ' + hint)}"
                    else:
                        line = f"  {dim(label)} {dim(frame)}"
                sys.stdout.write(f"\r\033[K{_truncate_to_width(line, tw)}\n")
            if self._collapsed:
                done_hidden = sum(1 for i, _ in results.items() if i >= self._display_n)
                summary = f"  ... and {self._n - self._display_n} more"
                if done_hidden:
                    summary += f" ({done_hidden} done)"
                sys.stdout.write(f"\r\033[K{dim(summary)}\n")
            if extra > 0:
                sys.stdout.write(f"\033[{extra}B")
            sys.stdout.flush()

    def finish(self):
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None
        if _use_color() and self._n > 0:
            self._redraw()


_parallel_display = None


def parallel_tools_start(tool_summaries):
    """Print all tool names and start in-place updating display.

    tool_summaries: list of (name, args_summary) tuples
    Returns: _ParallelDisplay instance
    """
    global _active_spinner, _parallel_display
    if _active_spinner:
        _active_spinner.stop()
        _active_spinner = None
    _parallel_display = _ParallelDisplay(tool_summaries)
    _parallel_display.start()
    return _parallel_display


def parallel_tool_update(index, elapsed, error=False, detail=""):
    """Update a specific tool line with completion status."""
    global _parallel_display
    if _parallel_display:
        _parallel_display.mark_done(index, elapsed, error, detail)



def parallel_tools_finish():
    """Stop parallel display and do final redraw."""
    global _parallel_display
    if _parallel_display:
        _parallel_display.finish()
        _parallel_display = None


# ── Turn / session summary ──────────────────────────────────────────────

def warn(message):
    """Display a warning message to the user."""
    _print(f"  {yellow('⚠')} {yellow(message)}")


def guard_overridden(guard_name, reason):
    """Display when a guard block is overridden by LLM-provided reason."""
    _print(f"  {yellow('⚡')} Guard override: {bold(guard_name)}")
    _print(f"     {dim(reason)}")


def guard_inject(message):
    """Display a guard inject message to the terminal (visible to user).
    
    Shows all lines with icon, subsequent lines indented to align with text.
    No truncation for reviewer visibility.

    Policy-gated: soft advisory echoes are hidden when show_guard_advisory is
    off. The advisory STILL reaches the model (agent._append_advisory), this
    only mutes the terminal echo.
    """
    if not _show_guard_advisory:
        return
    lines = [l for l in message.strip().split('\n') if l.strip()]
    if not lines:
        return
    _print(f"  🛡 {dim(lines[0].strip())}")
    for line in lines[1:]:
        _print(f"     {dim(line.strip())}")


def completion_signal(sentinel):
    """Display the authoritative completion marker AFTER the gate has passed.

    The raw sentinel is stripped from the live stream (SentinelStripper), so this
    is the single place the marker reaches the screen — only once the kernel's
    completion gate accepted the completion. This guarantees the marker never
    appears before, or alongside, a gate block.
    """
    _print()
    _print(green(bold(sentinel)) if _use_color() else sentinel)


def guard_block(message):
    """Display a guard block message to the terminal (visible to user).

    First line: red icon + summary. Subsequent lines indented.
    No truncation for reviewer visibility.

    Policy-gated: the 🚫 echo is hidden when show_guard_block is off (default),
    because a blocked guard firing on every trivial call is noise for a human
    reader. The block STILL reaches the model (kernel._apply_verdict injects the
    message) and the tool call is still prevented; only the terminal echo is
    muted. Unlike escalate, a block is overridable, so hiding its echo does not
    hide an irreversible decision from the operator.
    """
    if not _show_guard_block:
        return
    lines = [l for l in message.strip().split('\n') if l.strip()]
    if not lines:
        return
    _print(f"  {red('🚫')} {lines[0].strip()}")
    for line in lines[1:]:
        _print(f"     {line.strip()}")


def guard_escalate(message):
    """Display a guard escalate message to the terminal (visible to user).
    
    Escalate is stronger than inject but not a block — it demands attention
    but doesn't prevent execution. No truncation for reviewer visibility.
    """
    lines = [l for l in message.strip().split('\n') if l.strip()]
    if not lines:
        return
    _print(f"  {yellow('⚠️')} {lines[0].strip()}")
    for line in lines[1:]:
        _print(f"     {line.strip()}")


def turn_summary(turn_num, elapsed, input_tokens, output_tokens,
                 session_input_tokens=None, session_output_tokens=None,
                 usage_unknown_calls=0):
    _stop_all_spinners()
    _print()
    parts = [f"Turn {turn_num}", f"{elapsed:.1f}s"]
    if usage_unknown_calls:
        # The totals below are a LOWER BOUND, not the bill: calls whose stream
        # broke before the provider's tail usage chunk contributed nothing to
        # them. Saying so is the difference between an estimate and a lie.
        parts.append(yellow("↑? ↓?") + f" ({usage_unknown_calls} call"
                          f"{'s' if usage_unknown_calls != 1 else ''} unknown)")
        parts.append(f"≥↑{_fmt_tokens(input_tokens)} ≥↓{_fmt_tokens(output_tokens)}")
    else:
        parts.append(f"↑{_fmt_tokens(input_tokens)} ↓{_fmt_tokens(output_tokens)}")
    if session_input_tokens is not None:
        sym = "≥" if usage_unknown_calls else ""
        parts.append(f"Σ{sym}↑{_fmt_tokens(session_input_tokens)} "
                     f"{sym}↓{_fmt_tokens(session_output_tokens or 0)}")
    _print(dim(f"── {' | '.join(parts)} ──"))
    _print()


def interrupted():
    _stop_all_spinners()
    _print(yellow("\n  ⚠  Interrupted. Back to prompt."))


def goodbye():
    _stop_all_spinners()
    _print(green("\n  I'll remember where we left off. See you next time. 🚀\n"))


# ── Markdown rendering ──────────────────────────────────────────────────

def render_markdown(text):
    """Render markdown with basic syntax highlighting for terminal output."""
    if not _use_color():
        return text

    lines = text.split("\n")
    output = []
    in_code_block = False
    code_lang = ""

    for line in lines:
        if line.startswith("```"):
            in_code_block = not in_code_block
            if in_code_block:
                code_lang = line[3:].strip()
                output.append(dim(f"┌─ {code_lang}" if code_lang else "┌─"))
            else:
                output.append(dim("└─"))
                code_lang = ""
            continue

        if in_code_block:
            output.append(f"  {_c('36', line)}")
            continue

        if line.startswith("# "):
            output.append(bold(line))
        elif line.startswith("## "):
            output.append(bold(line))
        elif line.startswith("### "):
            output.append(bold(line))
        elif line.startswith("- ") or line.startswith("* "):
            output.append(f"  {line}")
        elif re.match(r"^\d+\.\s", line):
            output.append(f"  {line}")
        else:
            line = re.sub(r"`([^`]+)`", lambda m: _c("36", m.group(1)), line)
            line = re.sub(r"\*\*([^*]+)\*\*", lambda m: _c("1", m.group(1)), line)
            output.append(line)

    return "\n".join(output)
