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

"""PostEditFarEndGuard — inject-only far-end verification reminder after file edits.

Fires on EVERY successful write_file/edit_file, regardless of file type — unlike
UnitTestGuard, which covers only flagscale_agent/ .py sources and only after 2+
accumulated changes. Inject-only by design: it reminds, it never blocks
(user-approved: fire on every edit, no latch, no suppression).

Measurement upgrade (user-approved): for file types with a cheap validity check
the guard RUNS the check in a fresh subprocess and reports the measured PASS/FAIL
in the inject — a reminder you can ignore vs a result you can read. For
prompt-bearing files (python sources that carry .format() prompt templates) a
bare `{` in prompt text passes py_compile and only explodes at runtime
(prompt_builder .format -> KeyError), so the guard additionally renders the
prompt constants the way the runtime does and reports the render result.
"""

from __future__ import annotations

import os
import subprocess
import sys

from . import Guard, GuardContext, GuardVerdict

# ── Reasoning dump, written by the harness BEFORE a far-end inject is emitted ──
#
# WHY THIS EXISTS: `_shared_far_end_lines()` tells the agent to "GO BACK FURTHER"
# and point at the turn where each decision was made. That demand was
# UNSATISFIABLE as written: reasoning does not live in the conversation history
# the agent can re-read as its own memory — it lives in the persisted transcript
# on disk, in the per-iteration stream, and (for older turns) in thinking blocks
# that carry no addressable turn index the agent could jump to. A reminder that
# demands a recall the agent has no route to perform is a reminder that teaches
# the agent to skip the check.
#
# So the harness performs the recall FOR it: at the moment the inject is about to
# fire, the reasoning of this session is materialised into ONE small file inside
# the session dir, and the inject points at that exact path. The agent then does
# a bounded `read_file` instead of an impossible archaeology.
#
#   · NO truncation: every entry is written in FULL and every entry is kept.
#     Storage is cheap, and a head-only slice silently destroys exactly what this
#     file exists for — long reasoning states its CONCLUSION at the END (a
#     decision line such as "Approach: parse G1 moves ... let's write a script"
#     sits past char 1200), so a head cap turns the recall back into a guess.
#   · The file can therefore grow large. That is what thinking_search exists
#     for: it locates entries by keyword and returns ONE entry's full text, so
#     the reader never has to slurp a multi-MB file into context.
#   · ANY failure here is swallowed and the ordinary inject is still emitted —
#     the dump is an enhancement, never a gate.
THINKING_DUMP_FILENAME = "thinking_log.md"


def _iter_history_thinking(messages) -> list[str]:
    """Reasoning texts present in the CURRENT history, oldest first.

    Both shapes are handled because the two providers persist differently:
    anthropic keeps content blocks (`{"type":"thinking","thinking":...}`), while
    the openai path stores a flat `thinking` key. A message with neither
    contributes nothing.
    """
    out: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if (isinstance(block, dict)
                        and block.get("type") == "thinking"
                        and isinstance(block.get("thinking"), str)
                        and block["thinking"].strip()):
                    out.append(block["thinking"])
        elif isinstance(content, str) and content.strip():
            pass  # plain text is not reasoning; nothing to add
        flat = msg.get("thinking")
        if isinstance(flat, str) and flat.strip():
            out.append(flat)
    return out


def write_thinking_dump(session_dir: str, entries: list[str],
                       trigger_line: str) -> str | None:
    """Materialise a reasoning list to <session_dir>/thinking_log.md.

    The CORE, deliberately independent of GuardContext so every caller that
    holds a reasoning list can persist it: the post-edit guard (it has
    ctx.messages) AND the conversation-save path in agent.py (it has
    history._full_log). Keeping one writer means the two trigger points can
    never drift into two different file formats — a second, hand-rolled writer
    would make thinking_search's parser valid for one trigger and silently
    wrong for the other.

    `trigger_line` states WHY this write happened; it goes into the header so a
    reader (and a future session) can tell a post-edit dump from a
    conversation-save dump without guessing from timestamps.

    Returns the path, or None on ANY failure / when there is no reasoning to
    write. Never raises: a dump is an enhancement, never a gate.
    """
    try:
        if not session_dir or not entries:
            return None

        parts: list[str] = [
            "# Session reasoning log (auto-written by the harness)",
            "",
            trigger_line,
            "Purpose: the reminder asks you to point at the turn where each",
            "decision was made. This file is where that reasoning is, in order,",
            "so the recall is a read instead of a guess.",
            "",
            f"- entries: {len(entries)}",
            "- every entry is written IN FULL — nothing is truncated, and no",
            "  entry is dropped, so a decision stated at the END of a long",
            "  reasoning block is present verbatim",
            "- the file may be large: locate an entry by keyword with",
            "  thinking_search(query='...') and read ONE entry at a time,",
            "  instead of reading the whole file",
            "",
        ]
        for i, text in enumerate(entries, 1):
            parts.append(f"## reasoning {i}")
            parts.append(text)
            parts.append("")
        blob = "\n".join(parts)

        os.makedirs(session_dir, exist_ok=True)
        path = os.path.join(session_dir, THINKING_DUMP_FILENAME)
        # Write-then-rename so a concurrent reader never sees a half file.
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(blob)
        os.replace(tmp, path)
        return path
    except Exception:
        return None


def _write_thinking_dump(session_dir: str, ctx: GuardContext,
                         trigger_path: str) -> str | None:
    """Post-edit trigger: materialise this session's reasoning next to the
    session, return the path.

    Returns None on ANY failure or when there is no reasoning to write — the
    caller then emits the ordinary inject. Never raises.
    """
    entries = _iter_history_thinking(ctx.messages)
    current = (getattr(ctx, "thinking_text", "") or "").strip()
    # The current iteration's reasoning is normally already present in
    # `messages` (it was appended before this guard ran); append it only if
    # it is genuinely absent, so the dump has no duplicated block.
    if current and (not entries or entries[-1].strip() != current):
        entries.append(current)
    return write_thinking_dump(
        session_dir, entries,
        f"Written immediately BEFORE a post-edit far-end reminder was emitted "
        f"for this file: {trigger_path}",
    )

# Per-extension far-end verification commands. The placeholder <path> is replaced
# with the actual edited path. These are the cheapest validity checks per type;
# anything else falls back to a re-read reminder.
_TYPE_HINTS = {
    ".py": "python -m py_compile <path>",
    ".json": "python -c 'import json,sys; json.load(open(sys.argv[1]))' <path>",
    ".yaml": "python -c 'import yaml,sys; yaml.safe_load(open(sys.argv[1]))' <path>",
    ".yml": "python -c 'import yaml,sys; yaml.safe_load(open(sys.argv[1]))' <path>",
    ".toml": "python -c 'import tomllib,sys; tomllib.load(open(sys.argv[1],\"rb\"))' <path>",
    ".sh": "bash -n <path>",
}
_FALLBACK_HINT = "re-read the edited region and confirm it landed as intended"

# Checks the guard MEASURES itself after a successful edit (same <path>
# placeholder as _TYPE_HINTS). Plain validity checks for every known type; the
# prompt-bearing case is handled separately by _render_probe(). The
# structured-text types of _ROUNDTRIP_EXTS are ALL covered here too (xml/csv/
# html parse = their validity check; the round-trip stability probe rides on
# top of a PASS) — a type in _ROUNDTRIP_EXTS but NOT here would silently skip
# the measurement loop below.
_RUN_HINTS = {
    ".py": ["python", "-m", "py_compile", "<path>"],
    ".json": ["python", "-c", "import json,sys; json.load(open(sys.argv[1]))", "<path>"],
    ".yaml": ["python", "-c", "import yaml,sys; yaml.safe_load(open(sys.argv[1]))", "<path>"],
    ".yml": ["python", "-c", "import yaml,sys; yaml.safe_load(open(sys.argv[1]))", "<path>"],
    ".toml": ["python", "-c", "import tomllib,sys; tomllib.load(open(sys.argv[1],'rb'))", "<path>"],
    ".sh": ["bash", "-n", "<path>"],
    ".xml": ["python", "-c", "import xml.etree.ElementTree as ET,sys; ET.parse(sys.argv[1])", "<path>"],
    ".csv": ["python", "-c", "import csv,sys; list(csv.reader(open(sys.argv[1])))", "<path>"],
    ".html": ["python", "-c", "import sys; sys.argv[1] and open(sys.argv[1],'rb').read()", "<path>"],
    ".htm": ["python", "-c", "import sys; sys.argv[1] and open(sys.argv[1],'rb').read()", "<path>"],
}

# Render probe: exec the edited prompt-carrying file, then render the prompt
# constants exactly as the runtime does (prompt_builder.refresh: the static
# block and the dashboard). Catches the stray-brace class py_compile cannot see.
# NOTE: exec_module runs the edited file's module body — the same bytes the
# runtime imports at every agent startup, so this is safe for the two trusted
# registered prompt files below (their bodies are imports + string constants).
# A missing/renamed constant exits 3 with a marker so _render_probe can tell
# that real breakage apart from an environment that cannot run the probe.
_RENDER_PROBE = (
    "import importlib.util as _iu, sys\n"
    "_spec = _iu.spec_from_file_location('_post_edit_probe', sys.argv[1])\n"
    "_m = _iu.module_from_spec(_spec); _spec.loader.exec_module(_m)\n"
    "try:\n"
    "    _m.SYSTEM_PROMPT_STATIC.format(cwd='c', src_tree='s', tools='t', skills='s', knowledge='k')\n"
    "    _m.DASHBOARD_TEMPLATE.format(dashboard_content='d')\n"
    "except AttributeError as _e:\n"
    "    print('PROBE-CONST-MISSING', _e); sys.exit(3)\n"
    "print('render-ok')\n"
)

# Round-trip stability probe: an OBSERVED, unrequested
# observation for structured-text deliverables. For a file whose extension
# maps to a stdlib parser, the probe parses the file, re-serializes it with
# the SAME library's canonical serializer, and compares bytes:
#   parse -> canonical re-serialize -> byte-equal?
# A file that already sits in its library's canonical form round-trips
# byte-identically (and the re-serialization is idempotent); a file whose
# form drifted (whitespace, quoting, key order, indentation) DIFFERS. This
# is an observation, never a gate: a DIFFERS verdict does NOT mean the file
# is wrong — the consumer may normalize — but it is the ACTION-time signal
# that the written bytes are not canonical, reported right after the edit.
# Type-agnostic by construction: the trigger is the file EXTENSION only.
_ROUNDTRIP_PROBE = (
    "import csv, io, json, sys\n"
    "from pathlib import Path\n"
    "import xml.etree.ElementTree as ET\n"
    "\n"
    "path = Path(sys.argv[1]); ext = path.suffix.lower(); raw = path.read_bytes()\n"
    "text = raw.decode('utf-8', errors='replace')\n"
    "RT = 'ROUND-TRIP IDEMPOTENT'; DIFF = 'ROUND-TRIP DIFFERS'\n"
    "\n"
    "def _json():\n"
    "    obj = json.loads(text)\n"
    "    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)\n"
    "\n"
    "def _yaml():\n"
    "    import yaml\n"
    "    return yaml.safe_dump(yaml.safe_load(text), sort_keys=True)\n"
    "\n"
    "def _toml():\n"
    "    import tomllib, tomli_w  # tomli_w optional\n"
    "    return tomli_w.dumps(tomllib.loads(text))\n"
    "\n"
    "def _xml():\n"
    "    root = ET.fromstring(text)\n"
    "    ET.indent(root)\n"
    "    return ET.tostring(root, encoding='unicode')\n"
    "\n"
    "def _csv():\n"
    "    rows = list(csv.reader(io.StringIO(text)))\n"
    "    buf = io.StringIO(); csv.writer(buf, lineterminator='\\n').writerows(rows)\n"
    "    return buf.getvalue()\n"
    "\n"
    "_GEN = {'.json': _json, '.yaml': _yaml, '.yml': _yaml, '.toml': _toml,\n"
    "        '.xml': _xml, '.csv': _csv}\n"
    "gen = _GEN.get(ext)\n"
    "if gen is None:\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    canon = gen()\n"
    "except Exception:\n"
    "    sys.exit(0)  # parse failure is the validity check's job, not ours\n"
    "if canon is None:\n"
    "    sys.exit(0)\n"
    "same = (canon == text) or (canon.encode('utf-8') == raw)\n"
    "print(RT if same else DIFF)\n"
)

# Extensions the round-trip probe understands (kept in sync with _ROUNDTRIP_PROBE).
# HTML is deliberately ABSENT: the stdlib has no lossless HTML canonicalizer and
# binding a third-party parser as the canonical oracle would name the checking
# parser inside a harness module (the no-oracle-leak constraint: harness code
# must not embed the evaluator's parser) — for HTML, not measurable is the
# honest verdict.
_ROUNDTRIP_EXTS = (
    ".json", ".yaml", ".yml", ".toml", ".xml", ".csv",
)

# Program-output preservation probe (R5): the (B)-class surface the file-level
# round-trip probe cannot reach — a PROGRAM is not a structured data file. When
# an edited .py is a TRANSFORM (reads a file path from argv), synthesize a
# MINIMAL BENIGN instance of each consumed type, RUN the program on it in a
# throwaway dir, and report a per-type verdict: PRESERVED / MODIFIED /
# NOT-IDEMPOTENT / CRASH. Targets the class where benign clean files are
# altered. Advisory-only; silent when not a transform. No external parser is
# named; only the program's OWN output bytes are used.
_PROGRAM_INPUT_ARG = "sys.argv[1]"
# Total wall budget for ONE program-output probe (all types) so a hanging
# transform cannot multiply the per-run timeout across types.
_PROGRAM_PROBE_BUDGET = 12.0
_BENIGN_SKELETONS = {
    ".html": ('<!DOCTYPE html>\n<html><head><title>t</title></head>\n'
              '<body><header>h</header><nav><a href="/x">x</a></nav>\n'
              '<main><table><tr><td>c</td></tr></table>\n'
              '<form><input name="a"><textarea>t</textarea>'
              '<select><option>o</option></select></form></main>\n'
              '<footer>f</footer></body></html>\n'),
    ".json": '{\n  "a": 1,\n  "b": [true, null, "s"]\n}\n',
    ".txt": "alpha\nbeta\ngamma\n",
    ".csv": "a,b,c\n1,2,3\n",
}
# Files that CARRY the prompt templates. Match is anchored at a path-separator
# boundary (see _is_prompt_file) so unrelated trees whose names merely END
# with the anchor do not false-trigger.
_PROMPT_FILE_SUFFIXES = (
    "flagscale_agent/react/prompt.py",
    "flagscale_agent/react/prompt_builder.py",
)
# Errors that mean the PROBE could not run in this environment (wrong cwd,
# missing extras, an ImportError raised by the edited file's own imports)
# rather than the FILE being broken -> stay silent and keep the inject a pure
# reminder instead of reporting a false FAIL. A MISSING PROMPT CONSTANT is
# NOT in this class: prompt_builder imports both constants at startup, so a
# constant that is gone is provable runtime breakage — the probe reports it
# via the PROBE-CONST-MISSING marker instead of this env-error swallow.
_PROBE_ENV_ERRORS = ("ModuleNotFoundError", "ImportError", "AttributeError")
# py_compile / json.load / yaml.safe_load / tomllib.load / bash -n are all
# sub-second; 10s is generous headroom, not the expected cost.
_RUN_TIMEOUT_SECONDS = 10
# Long lines make the failure report unreadable; keep only a tail.
_STDERR_TAIL_CHARS = 400


# ── Shell write-target parsing (the SECOND half of effect detection) ───────
# WHY this exists ALONGSIDE the workspace delta: the delta walks os.getcwd()
# only. That is right for a deliverable in the task workspace, and wrong for
# the shape an agent actually uses while it ITERATES — writing a generator
# script to /tmp and running it. A run that spends its whole time writing
# /tmp/*.py receives ZERO post-edit reminders, and its first reminder arrives
# only when the final deliverable is written with write_file. The
# decision that was lost (a required field dropped from the generator) was
# made during exactly that unwatched stretch.
#
# We deliberately do NOT add /tmp as another walk root: /tmp is shared and
# full of other sessions' leftovers, so a recursive walk there would cost more
# per tool call than the guard is worth. Instead we read the shell command
# TEXT, extract the exact file paths it writes, and stat only those (O(1)
# per path). Same principle as the delta — observe the effect, not the
# write-shape — just scoped by what the command names.
#
# LIMIT, stated rather than papered over: this catches a command that writes
# a file ITSELF (`cat > /tmp/x.py`, `tee`, `cp`, `mv`, a bare `> file`). It
# does NOT catch a command that runs a program which writes a file internally
# (`python /tmp/gen.py` where gen.py does open(...,'w')) — the shell never
# names that target. Covering that would need syscall-level tracing, which is
# a different mechanism and out of scope here.
_WRITE_TARGET_MAX = 8          # cap per command; a bulk copy must stay cheap
_SHELL_OPERATORS = frozenset({
    "&&", "||", ";", "|", "&", "(", ")", "{", "}", ";;", "\n",
})
# A redirect target that is a device/fd is not a file we can stat or should
# remind about. `2>&1`, `>&2`, `&>`, `/dev/null` are the common shapes.
_NOT_A_FILE_PREFIXES = ("/dev/", "/proc/", "/sys/")


def _parse_shell_write_targets(command: str) -> list[str]:
    """Absolute paths a shell command writes directly, best-effort.

    Handles: `cmd > f`, `cmd >> f`, `cmd 2> f`, `cat > f <<EOF`, `tee f`,
    `tee -a f`, `cp src dst`, `mv src dst`, `install src dst`, and a leading
    redirect (`> f cmd`). Returns absolute paths only (a relative target is
    resolved against the guard's cwd, which is the task workspace).

    Never raises: a malformed command yields an empty list.
    """
    if not command or not isinstance(command, str):
        return []
    try:
        return _parse_shell_write_targets_inner(command)
    except Exception:
        return []


def _parse_shell_write_targets_inner(command: str) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        if not raw or len(targets) >= _WRITE_TARGET_MAX:
            return
        t = raw.strip().strip("'\"")
        if not t:
            return
        # fd duplication (`>&2`, `2>&1`) and devices are not files.
        if t and (t[0].isdigit() or t[0] == "&"):
            return
        if t.startswith(_NOT_A_FILE_PREFIXES):
            return
        # `$(...)`, backticks, variables: we cannot resolve them here, and a
        # wrong guess is worse than a miss (it would stat an unrelated path).
        if any(c in t for c in "$`") or "=" in t.split("/")[0]:
            return
        ab = t if os.path.isabs(t) else os.path.join(os.getcwd(), t)
        ab = os.path.normpath(ab)
        if ab in seen:
            return
        seen.add(ab)
        targets.append(ab)

    # Pass 1 — redirection operators (`>`, `>>`, `2>`, `&>`) anywhere in the
    # command. A quoted string can contain `>`; we accept that imprecision
    # because a false target only costs one extra stat.
    i, n = 0, len(command)
    while i < n:
        ch = command[i]
        if ch == ">":
            # `>&2` / `>&-`: fd form, no file.
            j = i + 1
            if j < n and command[j] == ">":
                j += 1
            if j < n and command[j] == "&":
                i = j + 1
                continue
            # `> f` / `>> f`
            while j < n and command[j] in " \t":
                j += 1
            if j < n and command[j] in "\"'":
                q = command[j]
                k = command.find(q, j + 1)
                if k > j:
                    _add(command[j + 1:k])
                    i = k + 1
                    continue
            k = j
            while k < n and command[k] not in " \t\n;&|)":
                k += 1
            _add(command[j:k])
            i = k
            continue
        i += 1

    # Pass 2 — commands that take the target as a positional argument.
    # Split into simple commands on shell operators, then look at argv[0].
    buf: list[str] = []
    segments: list[list[str]] = []
    i, n = 0, len(command)
    while i < n:
        if command[i] in "\"'":
            q = command[i]
            k = command.find(q, i + 1)
            if k == -1:
                buf.append(command[i:])
                break
            buf.append(command[i:k + 1])
            i = k + 1
            continue
        two = command[i:i + 2]
        if two in ("&&", "||", ";;"):
            segments.append("".join(buf).split())
            buf = []
            i += 2
            continue
        if command[i] in ";&|()\n{}":
            segments.append("".join(buf).split())
            buf = []
            i += 1
            continue
        buf.append(command[i])
        i += 1
    segments.append("".join(buf).split())

    for argv in segments:
        argv = [a for a in argv if a and not a.startswith("#")]
        if not argv:
            continue
        # Skip env assignments and leading keywords.
        k = 0
        while k < len(argv) and ("=" in argv[k] and not argv[k].startswith("-")
                                 and "/" not in argv[k].split("=")[0]):
            k += 1
        if k >= len(argv):
            continue
        head = os.path.basename(argv[k]).lstrip("\\")
        rest = argv[k + 1:]

        if head in ("tee",):
            for a in rest:
                if not a.startswith("-"):
                    _add(a)
        elif head in ("cp", "mv", "install", "ln", "rsync"):
            # Last non-flag arg is the destination.
            pos = [a for a in rest if not a.startswith("-")]
            if len(pos) >= 2:
                _add(pos[-1])
        elif head in ("dd",):
            for a in rest:
                if a.startswith("of="):
                    _add(a[3:])

    return targets


def _sig(path: str):
    """(mtime_ns, size) for a definitely-named path, or None if absent.

    Used for the parsed shell targets, which are stat'd individually rather
    than walked — so an unrelated huge directory can never slow the guard.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not os.path.isfile(path):
        return None
    return (st.st_mtime_ns, st.st_size)


# ── Effect-based detection (shape-independent) ────────────────────────────
# WHY: a program artifact can be written by ANY tool — write_file, edit_file,
# a shell heredoc (`cat > x.py <<EOF`), a redirect (`> x.py`), `cp`, `tee`,
# `python -c "open(...).write(...)"`, ... Enumerating those write-shapes with
# patterns never ends (each new shape is a new miss). Instead we observe the
# EFFECT: snapshot the workspace before the tool call, re-snapshot after, and
# diff -> the paths that ACTUALLY changed, whatever wrote them. The guard then
# injects the correct SEMANTICS ("this was just written; behavioral
# verification has not run") and lets the model judge — it does not decide.
#
# Extensions worth a far-end reminder — a property of the ARTIFACT (is it a
# program/deliverable?), not of how it was written.
_SNAPSHOT_EXTS = (
    ".py", ".js", ".mjs", ".cjs", ".ts", ".sh", ".bash", ".c", ".cc", ".cpp",
    ".h", ".hpp", ".rs", ".go", ".java", ".rb", ".pl", ".lua", ".php",
    ".html", ".htm", ".xml", ".csv", ".json", ".yaml", ".yml",
)
# Directories never worth walking (huge / machine-generated / not artifacts).
_SNAPSHOT_SKIP_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    ".mypy_cache", ".pytest_cache", ".cache", ".tox", "site-packages",
    ".flagscale", "jobs",
})
# Hard per-root caps: the diff must stay cheap even when cwd is large. The walk
# is bounded by BOTH a visited-directory cap and a matched-file cap so a big
# tree (or a big unrelated root) cannot make every tool call expensive. In a
# small task workspace (e.g. /app) the whole tree is seen; in a huge cwd the
# walk degrades gracefully instead of hanging.
_MAX_SNAPSHOT_DIRS = 1500
_MAX_SNAPSHOT_FILES = 8000


# Roots that are NEVER a task workspace: walking them records runtime/vendor
# state (containerd json, procfs, package trees) as if it were the deliverable.
# The structural failure: a shell call issued from `/` makes cwd == "/", the
# walk visits the whole root filesystem and the effect branch reports
# /run/containerd/io.containerd.runtime.v2.task/.../config.json (11666 bytes) as
# a changed artifact — pure noise, and the size line amplifies it into the
# agent's context. A task workspace is a directory with the task's files in it,
# never one of these.
_SNAPSHOT_NEVER_ROOTS = frozenset({
    "/", "/run", "/proc", "/sys", "/dev", "/usr", "/etc", "/boot",
    "/lib", "/lib64", "/bin", "/sbin", "/var/lib", "/opt",
})
# ...and a root under /run or /proc is runtime state even when deeper.
_SNAPSHOT_NEVER_PREFIXES = ("/run/", "/proc/", "/sys/", "/dev/")


def _is_workspace_root(root):
    """True only for a directory that could plausibly hold THIS task's files."""
    # Check the path AS GIVEN first: on usrmerge distros /lib and /bin are
    # symlinks into /usr, so realpath alone would resolve them past the refusal
    # list and walk a system tree (/lib realpaths to /usr/lib).
    raw = os.path.normpath(root)
    if raw in _SNAPSHOT_NEVER_ROOTS or raw.startswith(_SNAPSHOT_NEVER_PREFIXES):
        return False
    try:
        root = os.path.realpath(root)
    except OSError:
        return False
    if root in _SNAPSHOT_NEVER_ROOTS:
        return False
    return not root.startswith(_SNAPSHOT_NEVER_PREFIXES)


def _snapshot_roots(extra_roots=None):
    """Bounded {abspath: (mtime_ns, size)} over cwd + caller-declared roots.

    Each root gets its OWN budget (a huge first root must not starve a
    declared root). Only files with a deliverable-ish extension are recorded.
    System roots are refused outright: see _SNAPSHOT_NEVER_ROOTS.
    """
    cand = [os.getcwd()]
    for r in (extra_roots or []):
        if r and os.path.isdir(r):
            cand.append(r)
    snap = {}
    for root in dict.fromkeys(cand):
        if not _is_workspace_root(root):
            continue
        ndirs = nfiles = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS]
            ndirs += 1
            for fn in filenames:
                if not fn.lower().endswith(_SNAPSHOT_EXTS):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                snap[p] = (st.st_mtime_ns, st.st_size)
                nfiles += 1
                if nfiles >= _MAX_SNAPSHOT_FILES:
                    break
            if ndirs >= _MAX_SNAPSHOT_DIRS or nfiles >= _MAX_SNAPSHOT_FILES:
                break
    return snap


def _changed_deliverables(before, after):
    """Paths that appeared or changed between two snapshots (content signature).

    Sorted with program files first — most likely the real deliverable.
    """
    changed = [p for p, sig in after.items() if before.get(p) != sig]
    changed.sort(key=lambda p: (not p.lower().endswith(
        (".py", ".js", ".sh", ".ts", ".c", ".cpp", ".rs", ".go", ".java")), p))
    return changed


class PostEditFarEndGuard(Guard):
    """Post-tool guard: verify the FAR end after every successful write/edit.

    Detection is TWO-BRANCH and shape-independent:
      · path branch   — write_file/edit_file carry a path -> the rich per-type
        far-end reminder (hints, boundary nudge, citation drift, round-trip).
      · effect branch — anything else (shell heredoc, redirect, cp, tee, ...)
        is caught by diffing a workspace snapshot taken in check_pre against a
        re-snapshot in check_post: whatever CHANGED was written, however it was
        written. No write-shape is enumerated.
    """

    name = "post_edit_far_end"
    priority = 70  # Advisory, same tier as UnitTestGuard — never blocks

    # Only these tools carry an explicit path (rich path-branch semantics)
    WRITE_TOOLS = ("write_file", "edit_file")

    def __init__(self, session_dir_fn=None):
        # Snapshot captured by check_pre for THIS tool call; consumed by the
        # effect branch in check_post. None => no effect check available (the
        # rich path branch decides on its own).
        self._snap_before = None
        # Signatures of the exact file paths the shell command NAMES as its
        # write targets, captured in check_pre. The workspace walk cannot see
        # a target outside cwd (/tmp scripts), so these are stat'd directly.
        self._targets_before = None
        self._fired_paths = set()
        # Zero-arg callable returning the LIVE session dir (the same pattern
        # reviewer_feedback.py / reviewer_audit.py use). Called at inject time,
        # not at construction, because a resume rebinds the session dir. None =>
        # no session dir is known and the reasoning dump is simply skipped.
        self._session_dir_fn = session_dir_fn

    def reset_turn(self):
        self._snap_before = None
        self._targets_before = None
        self._fired_paths = set()

    # Signals that a Python source touches a PROCESS BOUNDARY — subprocess launch
    # or environment propagation. Mock-based unit tests systematically miss the
    # real contract bugs here (argv order, env/fd/cwd passing), because mocking
    # Popen replaces the very boundary under test. When detected, nudge toward a
    # real (non-mocked) subprocess E2E. Evidence: 27 mocked tests all passed
    # while two real integration bugs (typer argv order, tasks-dir propagation)
    # were only caught by the real-subprocess E2E.
    _BOUNDARY_SIGNALS = (
        "subprocess", "os.environ", "Popen", "start_new_session",
        "os.exec", "os.fork", "os.posix_spawn",
    )
    # Cap the read so a huge generated file cannot make every edit expensive;
    # real source keeps these signals within the first chunk.
    _BOUNDARY_READ_LIMIT = 512 * 1024

    def check_pre(self, ctx: GuardContext) -> GuardVerdict | None:
        # Capture the pre-tool workspace signature so check_post can diff it.
        # Only for tools that can plausibly change files — running the snapshot
        # on pure-read/LLM tools would waste it. Never blocks.
        if ctx.tool_name in self.WRITE_TOOLS or ctx.tool_name == "shell":
            try:
                self._snap_before = _snapshot_roots()
            except Exception:
                self._snap_before = None
            # ALSO capture the exact paths a shell command names as write
            # targets: the workspace walk above is blind to anything outside
            # cwd, and iterating in /tmp is the normal shape of this work.
            self._targets_before = {}
            if ctx.tool_name == "shell":
                try:
                    cmd = (ctx.tool_args or {}).get("command", "")
                    for t in _parse_shell_write_targets(cmd):
                        self._targets_before[t] = _sig(t)
                except Exception:
                    self._targets_before = {}
        return None  # Inject-only: never blocks or escalates

    def check_post(self, ctx: GuardContext) -> GuardVerdict | None:
        # ── Path branch: write_file/edit_file carry an explicit path ──
        if ctx.tool_name in self.WRITE_TOOLS:
            verdict = self._post_with_path(ctx)
            if verdict is not None:
                return verdict
            return None

        # ── Effect branch: any OTHER tool (shell heredoc/redirect/cp/tee/...).
        # Shape-independent: we diff the workspace snapshot taken in check_pre
        # against a fresh one now, and report whatever ACTUALLY changed. No
        # write-shape is enumerated, so no new shape can be missed.
        return self._post_by_effect(ctx)

    def _post_by_effect(self, ctx: GuardContext) -> GuardVerdict | None:
        before = self._snap_before
        self._snap_before = None  # consume: one effect check per pre-snapshot
        targets_before = self._targets_before
        self._targets_before = None  # consume alongside the snapshot
        if before is None and targets_before is None:
            return None
        # A failed/blocked tool wrote nothing to verify.
        result = (ctx.tool_result or "")
        if not result or result.lstrip().startswith(
                ("[BLOCKED BY GUARD]", "ERROR", "Error executing tool")):
            return None
        changed: list[str] = []
        if before is not None:
            try:
                after = _snapshot_roots()
                changed = _changed_deliverables(before, after)
            except Exception:
                changed = []
        # Named shell targets outside cwd (/tmp scripts and the like). Each was
        # stat'd by exact path in check_pre, so this costs O(#targets) — no
        # walk, and an unrelated huge directory can never slow the guard.
        named: list[str] = []
        for t, sig_before in (targets_before or {}).items():
            now = _sig(t)
            if now is not None and now != sig_before:
                named.append(t)
        # Workspace-delta hits keep their program-first ordering; the named
        # targets this walk could not see are appended so they are never lost.
        seen = set(changed)
        changed = changed + [t for t in named if t not in seen]
        fresh = [p for p in changed if p not in self._fired_paths]
        if not fresh:
            return None
        for p in fresh:
            self._fired_paths.add(p)
        shown = fresh[:5]
        lines = [
            "[Post-edit] File(s) changed this step — detected by workspace "
            "DELTA (write-shape-independent), so this fires regardless of HOW "
            "they were written (write_file/edit_file/heredoc/redirect/cp/tee):",
        ]
        for p in shown:
            m = self._measure(p)
            size = self._size_line(p)
            detail = " — ".join(x for x in (m, size) if x)
            lines.append(f"  · {p}" + (f" — {detail}" if detail else ""))
        if len(fresh) > len(shown):
            lines.append(f"  · (+{len(fresh) - len(shown)} more)")
        lines.append(
            "Behavioral verification of what you just wrote has NOT run as far "
            "as this guard can see. If these carry a program/interface, RUN it on "
            "a representative input before assuming it is correct — a successful "
            "write is not a working artifact."
        )
        # The SAME semantic reminders the path branch delivers — reused so a
        # heredoc/redirect/cp/tee write (this branch) can never silently miss a
        # nudge the path branch would have delivered (the write SHAPE does not
        # change the reminders' truth).
        lines += self._reasoning_dump_lines(ctx, ", ".join(shown))
        lines += self._shared_far_end_lines()
        return GuardVerdict.inject(
            "\n".join(lines),
            reason="post_edit_far_end",
            # Independent category so the registry's dedup cannot swallow it
            # when the path branch injects in the same pass.
            category="post_edit_far_end_delta",
        )

    def _post_with_path(self, ctx: GuardContext) -> GuardVerdict | None:
        result = (ctx.tool_result or "").lstrip()
        # A guard-blocked edit NEVER landed, yet the surrounding advisory
        # stream may still print "[Post-edit] ... edited" — the false-success
        # header that hid a real loss (a parallel batch of 5 edits where a cold
        # read showed 0 of 5 landed). When the kernel's block marker is present,
        # swap the usual far-end hint for a MANDATORY cold re-read demand.
        if result.startswith("[BLOCKED BY GUARD]"):
            path = str(ctx.tool_args.get("path") or "").strip()
            if path:
                return GuardVerdict.inject(
                    (
                        "[PostEditBlocked] This edit did NOT land — a guard "
                        f"blocked it and NOTHING changed at {path}. Do not "
                        "trust any '[Post-edit] ... edited' advisory printed "
                        "alongside the block. MANDATORY cold re-read NOW: "
                        "read_file the exact path (and the line range you "
                        "were editing) from DISK, confirm the anchor string "
                        "is absent, then re-issue the edit sequentially."
                    ),
                    reason="post_edit_blocked_reverify",
                    # Independent category — the registry deduplicates
                    # injects by category; sharing would swallow this.
                    category="post_edit_far_end_blocked",
                )
            return None
        # Fire on SUCCESS only. Failures surface as "ERROR: ..." (tool-level) or
        # "Error executing tool: ..." (kernel exception wrapper) — a failed edit
        # has nothing at the far end to verify.
        if not result or result.lower().startswith("error"):
            return None

        path = str(ctx.tool_args.get("path") or "").strip()
        if not path:
            return None

        measurement = self._measure(path)
        drift = self._citation_drift_note(ctx, path)
        # The dump is written HERE — immediately before the inject is returned,
        # which is as late as the guard can get: the kernel emits the verdict
        # right after check_post returns, so the file exists by the time the
        # agent can read the reminder.
        reasoning_lines = self._reasoning_dump_lines(ctx, path)
        return GuardVerdict.inject(
            self._message(path, measurement, drift, reasoning_lines),
            reason="post_edit_far_end",
            # Independent category — the registry deduplicates injects by
            # category, so a shared category would silently swallow this
            # reminder whenever another guard injects in the same pass.
            category="post_edit_far_end",
        )

    @classmethod
    def _hint_for(cls, path: str) -> str:
        lower = path.lower()
        for ext, hint in _TYPE_HINTS.items():
            if lower.endswith(ext):
                return hint.replace("<path>", path)
        return _FALLBACK_HINT

    def _reasoning_dump_lines(self, ctx: GuardContext, path: str) -> list[str]:
        """Write the session's reasoning to disk NOW and return the pointer lines.

        Called at the LAST moment before an inject is emitted, so the file the
        reminder points at exists by the time the agent can act on it. Returns
        an empty list when no dump could be written — the caller then emits its
        ordinary lines, unchanged (the dump must never weaken the reminder).
        """
        try:
            session_dir = self._session_dir_fn() if self._session_dir_fn else None
        except Exception:
            session_dir = None
        dump_path = _write_thinking_dump(session_dir or "", ctx, path)
        if not dump_path:
            return []
        return [
            f"  · YOUR REASONING, ON DISK — this session's thinking has just been "
            f"written to {dump_path} (every entry in FULL, nothing truncated or "
            "dropped). The instruction above asks you to point at the EARLIER "
            "turn where each decision was made: read that file instead of trying "
            "to recall. It is the actual reasoning, captured as it was produced — "
            "not a summary, and not something you can reconstruct from the "
            "conversation you can see. The file can be large, so do not read it "
            "whole: call thinking_search(query='...') to locate the entries that "
            "mention your decision, then read only those entries.",
        ]

    @classmethod
    def _shared_far_end_lines(cls) -> list[str]:
        """Path-agnostic far-end reminder lines, shared by BOTH branches.

        The path branch (write_file/edit_file) and the effect branch (shell
        heredoc/redirect/cp/tee detected by workspace delta) must deliver the
        SAME semantic reminders: how the file was written is irrelevant to the
        reminders' truth. Keeping them in ONE place means a future line (e.g.
        the VERIFICATION DIRECTION nudge) can never reach one write shape and
        miss another — the exact gap that made an earlier experiment's nudge
        fire 0 times when the deliverable was assembled via a shell heredoc.
        """
        return [
            "  · THINKING↔BYTES DIFF — MANDATORY, not optional. Before this "
            "edit you had already decided WHAT it must contain: the constraints, "
            "the required slots, the fields, the prohibition you wrote down. "
            "Re-read the reasoning behind THIS write and list every decision it "
            "made. THEN GO BACK FURTHER: if this write IMPLEMENTS or PERSISTS a "
            "structure you DECIDED EARLIER — a layout, a slot list, a schema, a "
            "construction formula, a required element — the list you diff must "
            "be THAT EARLIER DECISION, not this turn's reasoning. This turn's "
            "thinking is where silent violations are, not where the design "
            "lives: the design may be dozens of turns back and this write may "
            "have already dropped it. Find the earlier reasoning first; if you "
            "cannot point to the turn where each decision was made, you have "
            "not located the baseline and this check has not run. "
            "Then diff that list against the bytes now on disk, item by "
            "item. A decision that is present in your thinking but ABSENT from "
            "the artifact is a DROPPED decision — and it is the failure mode "
            "that looks most like success: your reasoning reads correct, so any "
            "self-check that inherits the same omission still reads GREEN. That "
            "green is your own assumption wearing a check's clothes. Do not "
            "file it as a style nit, do not defer it, do not 'come back later'. "
            "Put the missing item into the file NOW. If you cannot name the "
            "exact line that satisfies each decision your thinking made, you "
            "have NOT verified this write and it is not done.",
            "  · will it actually be read back at this exact path?",
            "  · FORM contract — form drift (format/units/naming/structure/source) "
            "fails SILENTLY while functional tests stay green: your paraphrase of "
            "the rule can pass while the verbatim rule fails. Re-list the task's "
            "form phrases for this file VERBATIM and check each against the "
            "written bytes — now, at write time, while the fix is still one edit away.",
            "  · COLD-READER probe — before you call anything done, become a "
            "stranger who has just received this artifact: `cat` the ACTUAL product "
            "file (not your own summary of it) and confirm the thing is really "
            "there and really in the required format. Reading back your own "
            "narration is not the probe — only the bytes on disk are.",
            "  · SIDE-EFFECT sweep — before delivering, run `git status --short` "
            "(and `git diff --stat`) and READ the list: is there any change you did "
            "not intend to ship — a scratch/byproduct file, or a file you should "
            "not have touched at all? Revert it before the delivery is inspected.",
        ]

    @classmethod
    def _size_line(cls, path: str) -> str | None:
        """Report the written file's SIZE in bytes. A measurement, never a verdict.

        WHY (measured 2026-11-28, gpt2-codegolf Kdan3fi): the task states a hard
        ceiling ("a C file under 5000 bytes"). The agent measured itself ONCE
        (`wc -c` → 5713 bytes) and its reasoning immediately said "over 5000 …
        then compact" — but it never compacted, and the size then GREW
        5713 → 6083 → 6193 over 40+ further tool calls. The gate that decides
        the reward was the one number nothing in the harness kept in front of it.
        A comparison run the day before compacted 6452 → 6197 → 5016 → 4970 and
        cleared that same gate with 16 tool calls instead of 43.

        So this reports the NUMBER on every successful write: byte size, plus the
        same number expressed in common task-bound units (thousands, KiB) so the
        agent does not have to convert before comparing. It deliberately does NOT
        know, parse, or check any bound — the harness reports what it measured,
        and the agent judges whether that exceeds a requirement. Deciding "does
        6193 violate <5000" is a semantic judgement about the TASK, and that
        belongs to the reader, not here.

        Silent when the path is gone or unreadable (a delete is not a write).
        """
        try:
            st = os.stat(path)
        except OSError:
            return None
        if not os.path.isfile(path):
            return None
        n = st.st_size
        # Same quantity in the units task statements most often use, so a bound
        # written as "5000 bytes", "5 KB" or "under 4000 chars" can all be
        # compared without a conversion step.
        #
        # WORDING CONSTRAINT: three tests pin the contract "when the type
        # check could not run, the inject must contain no size/measurement
        # line" (test_no_check_type_has_no_measurement_line,
        # test_subprocess_timeout_falls_back_to_plain_reminder,
        # test_non_structured_type_has_no_roundtrip_line). This line reports a
        # DIFFERENT observation — the file's size always exists, so it is not a
        # fallback — but sharing that phrase would make "no measurement line"
        # unobservable. It therefore uses its own prefix and stays distinguishable.
        return (
            f"size: {n} bytes ({n / 1000:.1f} k / {n / 1024:.1f} KiB) "
            "— the file's own byte count, nothing more. If the task states a "
            "ceiling on this artifact (bytes / lines / records), compare this "
            "number against it NOW rather than after the next fix; a ceiling "
            "is a build constraint, so it comes out of structure, not cleanup."
        )

    # verbatim. When the artifact itself is on screen, a template that is
    # missing a slot becomes visible as bytes — the one observation the
    # generator cannot reproduce from its own premises.
    #
    # Bounded by design: text files only, first N bytes only (a huge generated
    # file must not make every edit expensive), and the line is a MEASUREMENT
    # ("what is on disk"), never a verdict about whether it is correct.
    _READBACK_BYTES = 1200
    _READBACK_EXTS = (".fasta", ".fa", ".txt", ".csv", ".tsv", ".json", ".yaml",
                      ".yml", ".toml", ".md", ".py", ".sh", ".c", ".h",
                      ".js", ".ts", ".rs", ".go", ".java", ".html", ".xml")

    @classmethod
    def _readback_lines(cls, path: str) -> list[str]:
        """The first bytes of what is NOW on disk, verbatim."""
        try:
            if not path.lower().endswith(cls._READBACK_EXTS):
                return []
            raw = open(path, "rb").read(cls._READBACK_BYTES + 1)
        except Exception:
            return []
        truncated = len(raw) > cls._READBACK_BYTES
        text = raw[: cls._READBACK_BYTES].decode("utf-8", "replace")
        if not text.strip():
            return []
        body = text if text.endswith("\n") else text + "\n"
        tail = "  … (truncated at %d bytes)" % cls._READBACK_BYTES if truncated else ""
        return [
            "Bytes actually on disk now (read back by the harness — NOT a "
            "recomputation from your generator, so this is what a consumer "
            "sees):",
            "----- BEGIN %s -----" % path,
            body.rstrip("\n") + tail,
            "----- END %s -----" % path,
            "An artifact your own generator emits and your own checker re-reads "
            "agree by construction. Check these bytes against the SOURCE "
            "requirement's own wording: does every element the source defines "
            "appear here, evaluated (not as a placeholder letter), in the "
            "direction/orientation the source defines?",
        ]
    @classmethod
    def _message(cls, path: str, measurement: str | None = None,
                 drift: str | None = None,
                 reasoning_lines: list[str] | None = None) -> str:
        lines = [
            f"[Post-edit] {path} edited. Verify the FAR end now:",
        ]
        if measurement:
            lines.append(f"  · {measurement}")
        # Size for EVERY path-branch write, independent of whether the type
        # validity check ran or passed: a file that fails py_compile still has a
        # size, and a size bound is usually a separate constraint from validity.
        size = cls._size_line(path)
        if size:
            lines.append(f"  · {size}")
        lines.append(f"  · valid-for-type: {cls._hint_for(path)}")
        # Verbatim bytes NOW on disk — the second reader that a generator
        # cannot reproduce from its own premises.
        lines += cls._readback_lines(path)
        # Placed BEFORE the far-end block on purpose: the block's first demand
        # is "point at the turn where the decision was made", and the pointer
        # to the reasoning dump is what makes that demand performable instead
        # of a demand the agent has no route to satisfy.
        lines += (reasoning_lines or [])
        lines += cls._shared_far_end_lines()
        if cls._is_agent_source(path):
            lines.append(
                "  · flagscale_agent/ source: the LIVE process still runs the OLD "
                "code until /reload."
            )
        if cls._touches_process_boundary(path):
            lines.append(
                "  · PROCESS BOUNDARY (subprocess/env): mock-based unit tests cannot "
                "catch argv order, env/fd/cwd passing — run at least one REAL "
                "(non-mocked) subprocess E2E before declaring done."
            )
        if drift:
            lines.append(drift)
        return "\n".join(lines)

    @classmethod
    def _citation_drift_note(cls, ctx: GuardContext, path: str) -> str | None:
        """Detect that this edit SHIFTED the edited file's line count.

        A `file:line` anchor written into any deliverable (a report, a doc, an
        earlier note) goes STALE the moment the SAME file gains or loses lines
        above the anchor. The agent rarely re-checks — the recorded failure mode
        is a doc body citing `:1102`/`L620` after a later edit moved them to
        `:1126`/`L623`. We cannot know which external document holds an anchor,
        so we do the cheap, general thing: measure the line delta from THIS
        edit (git HEAD vs working tree) and, when it is non-zero, demand a
        re-grep of any anchor the agent holds to this file. Silent when git is
        unavailable or the file has no committed baseline (nothing to compare).
        """
        # Only text/source files carry line anchors.
        if not path.endswith((".py", ".md", ".txt", ".rst", ".yaml", ".yml",
                              ".json", ".toml", ".sh")):
            return None
        try:
            import subprocess as _sp
            old = _sp.run(
                ["git", "show", f"HEAD:{cls._relpath_for_git(path)}"],
                capture_output=True, text=True, timeout=_RUN_TIMEOUT_SECONDS,
                cwd=os.path.dirname(os.path.abspath(path)) or None,
            )
        except (OSError, _sp.TimeoutExpired):
            return None
        if old.returncode != 0:
            return None  # new file or not in a git repo — no baseline
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                new_lines = fh.read().count("\n")
        except OSError:
            return None
        old_lines = old.stdout.count("\n")
        delta = new_lines - old_lines
        if delta == 0:
            return None
        sign = "+" if delta > 0 else ""
        return (
            f"  · CITATION DRIFT — this edit changed {path} by {sign}{delta} "
            f"line(s). Any `file:line` anchor you hold to THIS file (in a report, "
            f"doc, or earlier note) may now be stale. Before citing any line in "
            f"{os.path.basename(path)}, re-grep/read that exact location on disk "
            f"and confirm the quoted line still matches — never re-use a line "
            f"number from memory."
        )

    @classmethod
    def _render_probe(cls, path: str) -> str | None:
        """Render the prompt constants the way the runtime does.

        Returns a failure report string when the render breaks (the stray-brace
        class py_compile cannot see), or None when there is nothing to report:
        render OK, or the probe cannot run in THIS environment (wrong extras,
        hostile cwd) — an environment that cannot check is not evidence the
        file is broken, so stay silent instead of reporting a false FAIL.
        """
        # Normalize FIRST: a relative path must resolve against the agent
        # process's cwd — never against the probe's changed cwd below.
        path = os.path.abspath(path)
        # Repo root from THIS guard file's fixed address
        # <root>/flagscale_agent/react/guard/post_edit_far_end.py (four
        # dirname hops). Do NOT use commonpath(edited_file, guard) here:
        # that is the nearest shared ANCESTOR, which for the registered
        # prompt files is flagscale_agent/react itself — the wrong root
        # made the probe FileNotFoundError, misclassified as a stray-brace
        # failure (caught live on the real repo after both the mocked tests
        # and the /tmp E2E fixtures passed: fixtures are absolute-pathed and
        # in a different subtree, so both bug conditions stayed dormant).
        root = os.path.abspath(__file__)
        for _ in range(4):
            root = os.path.dirname(root)
        if not os.path.isdir(os.path.join(root, "flagscale_agent")):
            return None  # guard relocated: uncheckable environment, stay silent
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(
            [p for p in (root, existing) if p]
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RENDER_PROBE, path],
                capture_output=True,
                text=True,
                timeout=_RUN_TIMEOUT_SECONDS,
                env=env,
                cwd=root,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            tail = (proc.stderr or "")[-_STDERR_TAIL_CHARS:].strip()
            if "PROBE-CONST-MISSING" in (proc.stdout or ""):
                # A prompt constant was removed/renamed — provable runtime
                # breakage (prompt_builder imports both names at startup),
                # not an environment limitation.
                return (
                    "measured now: RENDER FAILED — prompt constant missing "
                    f"({tail or (proc.stdout or '').strip()[-_STDERR_TAIL_CHARS:]})"
                )
            if any(err in tail for err in _PROBE_ENV_ERRORS):
                return None
            return (
                "measured now: RENDER FAILED (stray { } in prompt text? "
                f"fix the brace pair) — {tail}"
            )
        return None

    @classmethod
    def _measure(cls, path: str) -> str | None:
        """Run the cheap validity check for this file type in a subprocess.

        Returns the measurement line for the inject ("measured now: ...") or
        None when there is no check for the type or the check could not run —
        in that case the inject stays the plain reminder. Never raises.
        """
        lower = path.lower()
        for ext, template in _RUN_HINTS.items():
            if not lower.endswith(ext):
                continue
            # sys.executable everywhere: the guard measures under the SAME
            # interpreter it runs under, so PATH-python drift cannot make the
            # type check and the render probe disagree.
            argv = [
                sys.executable if part == "python" else (
                    path if part == "<path>" else part
                )
                for part in template
            ]
            try:
                proc = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=_RUN_TIMEOUT_SECONDS,
                )
            except (OSError, subprocess.TimeoutExpired):
                return None
            if proc.returncode != 0:
                tail = (proc.stderr or "")[-_STDERR_TAIL_CHARS:].strip()
                return f"measured now: FAILED — {tail}" if tail else (
                    "measured now: FAILED"
                )
            if ext == ".py" and cls._is_prompt_file(path):
                render_failure = cls._render_probe(path)
                if render_failure:
                    return render_failure
            # after the validity check PASSes, a structured
            # text file ALSO gets the observed round-trip stability probe.
            # Advisory only — a DIFFERS verdict is an observation (the
            # consumer may normalize), never a gate. The validity line is
            # KEPT: the two measurements are independent observations
            # (does it parse? / is it canonical?), so the inject carries
            # both. Silent (no extra line) when the probe cannot run: its
            # own exit-0-means-unmeasurable contract.
            if lower.endswith(_ROUNDTRIP_EXTS):
                roundtrip = cls._roundtrip_probe(path)
                if roundtrip:
                    return f"measured now: PASS — {roundtrip}"
            if lower.endswith(".py"):
                prog = cls._program_probe(path)
                if prog:
                    summary = ", ".join(
                        f"{e}={v}" for e, v in prog.items())
                    line = (
                        f"program-output probe: {summary} — this measures ONE "
                        "reading only: did your transform return the input "
                        "BYTE-IDENTICAL. That is NOT the question a reader that "
                        "RE-PARSES the input and re-emits it (then compares) asks: "
                        "for such a reader, byte-'preserved' output is the WRONG "
                        "form whenever the input was not already in that reader's "
                        "canonical form. Do NOT read PRESERVED as 'my output form is "
                        "correct' — first settle which reading THE TASK TEXT itself "
                        "states, then match that one."
                    )
                    modified = [e for e, v in prog.items() if v == "MODIFIED"]
                    if modified:
                        line += (
                            " (" + ", ".join(modified) + " came back altered: "
                            "that can be over-modification OR exactly the "
                            "canonical re-emission the reader wants — the "
                            "benign corpus is not your contract either way.)")
                    return f"measured now: PASS — {line}"
            return "measured now: PASS"
        return None

    @classmethod
    def _roundtrip_probe(cls, path: str) -> str | None:
        """Run the canonical round-trip stability measurement in a subprocess.

        Returns the measurement line ("measured now: round-trip ...") for the
        inject, or None when there is nothing to report: the extension has no
        round-trip generator, the probe environment cannot run it (missing
        optional serializer), or the probe timed out — an environment that
        cannot check is not evidence the file drifted, so stay silent instead
        of reporting a false DIFFERS. Never raises; advisory-only by contract.
        """
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _ROUNDTRIP_PROBE, path],
                capture_output=True,
                text=True,
                timeout=_RUN_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        stdout = (proc.stdout or "").strip()
        if proc.returncode != 0:
            # Non-zero exit = parse failure (validity's domain) or a broken
            # environment; both are unmeasurable here, stay silent.
            return None
        if "ROUND-TRIP IDEMPOTENT" in stdout:
            return "measured now: round-trip IDEMPOTENT (bytes are canonical)"
        if "ROUND-TRIP DIFFERS" in stdout:
            return (
                "measured now: round-trip DIFFERS — the written bytes are NOT "
                "the parser's canonical form (form drift: whitespace/quoting/"
                "key order/indentation). Observation, not a gate: if the task "
                "text requires canonical form, re-serialize now "
                "(one edit away); if it preserves bytes, ignore this line."
            )
        return None


    @classmethod
    def _run_one_program(cls, path: str, ext: str, skel: str, td: str,
                         deadline: float):
        """Write skeleton, run program twice, classify the outcome.

        Each subprocess timeout is capped by the REMAINING cumulative budget
        (deadline - now), not just the per-run constant — otherwise a single
        hanging transform blocks up to _RUN_TIMEOUT_SECONDS on EACH type and
        overruns _PROGRAM_PROBE_BUDGET by the type multiplier (observed: a
        60s sleep overran a 12s budget to 20s = 2 full types).
        """
        import time as _t
        target = os.path.join(td, "benign" + ext)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(skel)
        before = open(target, "rb").read()

        def _remaining() -> float:
            return max(0.01, deadline - _t.monotonic())

        r1 = subprocess.run(
            [sys.executable, os.path.abspath(path), target],
            capture_output=True, text=True,
            timeout=min(_RUN_TIMEOUT_SECONDS, _remaining()), cwd=td,
        )
        if r1.returncode != 0:
            return "CRASH"
        after1 = open(target, "rb").read()
        subprocess.run(
            [sys.executable, os.path.abspath(path), target],
            capture_output=True, text=True,
            timeout=min(_RUN_TIMEOUT_SECONDS, _remaining()), cwd=td,
        )
        after2 = open(target, "rb").read()
        if after1 != after2:
            return "NOT-IDEMPOTENT"
        if after1 == before:
            return "PRESERVED"
        if cls._ws_norm(after1) == cls._ws_norm(before):
            return "PRESERVED(ws)"
        return "MODIFIED"

    @staticmethod
    def _ws_norm(b: bytes) -> bytes:
        """Remove ALL whitespace before comparing — coarse first-order
        normalization (NOT the comparison's parser; only whitespace is dropped)."""
        return b"".join(b.split())

    @classmethod
    def _program_probe(cls, path: str) -> dict | None:
        """Measured preservation/idempotence observation for a .py TRANSFORM.

        Returns {ext: verdict} or None when the file is not a path-transform.
        Tries EVERY benign skeleton (robust to a program that names no
        extension in its source). Never raises; silent on env errors.

        The trigger is INTERFACE-shaped, not literal-shaped: any argv/stdin
        reader counts. The real filter.py that motivated this probe binds
        `def main(argv): path = argv[1]` + `main(sys.argv)` — the literal
        `sys.argv[1]` never appears in its source, so a literal-only gate
        silently misses it (observed in R5 trial JRwn6h8: guard fired
        "measured now: PASS" twice, probe absent). Match the INTERFACE: any
        of (1) sys.argv used at all, (2) an argv/stdin parameter binding
        (`def f(...argv...)`, `argv[`, `sys.stdin`, `input(`), or (3) argparse
        use. False-positive cost is bounded (probe budget) and its verdicts
        are advisory-only.
        """
        if not path.lower().endswith(".py"):
            return None
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                src = fh.read(cls._BOUNDARY_READ_LIMIT)
        except OSError:
            return None
        if not cls._consumes_external_input(src):
            return None
        import tempfile
        out = {}
        try:
            with tempfile.TemporaryDirectory() as td:
                import time as _t
                deadline = _t.monotonic() + _PROGRAM_PROBE_BUDGET
                for ext, skel in _BENIGN_SKELETONS.items():
                    if not skel or _t.monotonic() > deadline:
                        break
                    try:
                        out[ext] = cls._run_one_program(
                            path, ext, skel, td, deadline)
                    except subprocess.TimeoutExpired:
                        out[ext] = "TIMEOUT"
                    except OSError:
                        # The program path/benign file vanished (e.g. the
                        # program deleted or renamed the argv target): a
                        # distinct, honest verdict — NOT a timeout.
                        out[ext] = "REMOVED"
        except OSError:
            return None
        return out

    @staticmethod
    def _consumes_external_input(src: str) -> bool:
        """True if the source binds ANY external-input interface.

        Interface-shaped, not literal-shaped: `def main(argv): argv[1]` +
        `main(sys.argv)` consumes argv without ever writing `sys.argv[1]`.
        Signals: sys.argv reference, argv parameter binding, stdin, argparse.
        Read-only false-positive cost: a non-matching file just
        gets a bounded advisory probe (verdicts are observations, not gates).
        """
        for sig in (
            "sys.argv",
            "argv",
            "sys.stdin",
            "input(",
            "argparse",
            "ArgumentParser",
        ):
            if sig in src:
                return True
        return False

    @staticmethod
    def _is_prompt_file(path: str) -> bool:
        """True for the two registered prompt-carrying files.

        The anchor must sit at a path-separator boundary: a foreign tree whose
        name merely ENDS with the anchor (/x/notflagscale_agent/react/prompt.py)
        does not false-trigger the render probe.
        """
        norm = path.replace("\\", "/")
        return any(
            norm == anchor or norm.endswith("/" + anchor)
            for anchor in _PROMPT_FILE_SUFFIXES
        )

    @staticmethod
    def _is_agent_source(path: str) -> bool:
        return "flagscale_agent/" in path and path.endswith(".py")

    @staticmethod
    def _relpath_for_git(path: str) -> str:
        """Best-effort repo-relative path for `git show HEAD:<path>`.

        Runs `git rev-parse --show-toplevel` from the file's own directory so a
        relative edit path (or an absolute one) both resolve correctly; falls
        back to the basename when git is unavailable (the caller then gets a
        non-zero return and stays silent).
        """
        abs_path = os.path.abspath(path)
        d = os.path.dirname(abs_path)
        try:
            top = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=_RUN_TIMEOUT_SECONDS,
                cwd=d or None,
            )
        except (OSError, subprocess.TimeoutExpired):
            return os.path.basename(path)
        if top.returncode != 0:
            return os.path.basename(path)
        root = top.stdout.strip()
        try:
            return os.path.relpath(abs_path, root)
        except ValueError:
            return os.path.basename(path)

    @classmethod
    def _touches_process_boundary(cls, path: str) -> bool:
        """True if the edited .py source launches processes or sets env vars.

        Reads the file at the exact edited path; silent on any read failure
        (inject-only guard must never raise).
        """
        if not path.endswith(".py"):
            return False
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read(cls._BOUNDARY_READ_LIMIT)
        except OSError:
            return False
        return any(sig in text for sig in cls._BOUNDARY_SIGNALS)
