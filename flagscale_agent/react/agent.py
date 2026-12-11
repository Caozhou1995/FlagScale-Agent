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

"""FlagScale Agent - ReAct loop with composable Guard/Judge architecture.

No Mixin inheritance. State is owned by Guard instances.
Scene + Profile parameterize behavior without subclassing.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
import weakref
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.filters import vi_insert_mode, emacs_insert_mode
from prompt_toolkit.styles import Style as PromptStyle

from flagscale_agent.react import display
from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.history import HistoryManager
from flagscale_agent.react.providers import get_provider
from flagscale_agent.react.retry import retry_with_backoff, _is_context_limit_error
from flagscale_agent.react.session import (
    save_conversation, load_conversation, mark_completed,
    find_resumable_sessions, list_sessions, get_session_dir,
    acquire_session_lock, release_session_lock, get_session_lock_holder,
    SessionLockedError, dir_empty_except_lock, SESSION_LOCK_FILE,
    clean_stale_empty_sessions, real_user_input,
)
from flagscale_agent.react.skills import SkillManager
from flagscale_agent.react.tools import ToolRegistry
from flagscale_agent.react.tools.edit_file import EditFileTool
from flagscale_agent.react.tools.load_knowledge import LoadKnowledgeTool
from flagscale_agent.react.tools.load_skill import LoadSkillTool
from flagscale_agent.react.tools.read_file import ReadFileTool
from flagscale_agent.react.tools.read_image import ReadImageTool
from flagscale_agent.react.tools.read_task_statement import TaskStatementReadersTool
from flagscale_agent.react.tools.shell import ShellTool, ShellJobsTool
from flagscale_agent.react.tools.write_file import WriteFileTool
from flagscale_agent.react.tools.web_fetch import WebFetchTool
# find_log removed - merged into monitor

from flagscale_agent.react.memory import Memory
from flagscale_agent.react.multi_agent.dispatch import DispatchManyTool
from flagscale_agent.react.multi_agent.report_result import ReportResultTool
from flagscale_agent.react.multi_agent.reunite import PollTasksTool
from flagscale_agent.react.multi_agent.resume import ResumeChildTool
from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool
from flagscale_agent.react.multi_agent.wiring import (
    resolve_worker_query, resolve_resume_query, finalize_worker_if_no_report,
    is_worker, WORKER_ROLE_PREFIX, MULTI_AGENT_NUDGE_SUFFIX,
)
from flagscale_agent.react.tools.memory_write import MemoryWriteTool
from flagscale_agent.react.tools.memory_read import MemoryReadTool
from flagscale_agent.react.tools.memory_list import MemoryListTool
from flagscale_agent.react.proposals import ProposalRegistry
from flagscale_agent.react.tools.proposal import ProposalTool
from flagscale_agent.react.plan import TaskPlan
from flagscale_agent.react.tools.monitor import FlagScaleTrainMonitorTool
from flagscale_agent.react.tools.plan_create import PlanCreateTool
from flagscale_agent.react.tools.plan_update import PlanUpdateTool
from flagscale_agent.react.tools.plan_status import PlanStatusTool
from flagscale_agent.react.tools.inspect_checkpoint import InspectCheckpointTool
from flagscale_agent.react.tools.evict import EvictTool

from flagscale_agent.react.tools.recall import RecallTool

from flagscale_agent.react.guard.safety import ShellSafetyGuard

from flagscale_agent.react.guard.context_pressure import ContextPressureGuard
from flagscale_agent.react.guard.plan import PlanGuard
from flagscale_agent.react.guard.training_monitor import TrainingMonitorGuard

from flagscale_agent.react.guard.package_search import PackageSearchGuard

from flagscale_agent.react.guard.find_guard import FindGuard
from flagscale_agent.react.guard.shell_jobs_wait import ShellJobsWaitGuard

from flagscale_agent.react.guard.unit_test import UnitTestGuard
from flagscale_agent.react.guard.knowledge_index import KnowledgeIndexGuard
from flagscale_agent.react.guard.post_edit_far_end import PostEditFarEndGuard
from flagscale_agent.react.guard.deliverable_survival import DeliverableSurvivalGuard
from flagscale_agent.react.guard.system_prompt_remind import SystemPromptRemindGuard
from flagscale_agent.react.guard.kill_safety import KillSafetyGuard
from flagscale_agent.react.guard.poll_spacing import PollSpacingGuard
from flagscale_agent.react.guard.memory_discipline import MemoryDisciplineGuard
from flagscale_agent.react.guard.memory_post_check import MemoryPostCheckGuard
from flagscale_agent.react.guard.first_e2e_run import FirstE2eRunGuard
from flagscale_agent.react.guard.time_budget import TimeBudgetGuard
from flagscale_agent.react.guard.reviewer_deadline import ReviewerDeadlineGuard
from flagscale_agent.react.guard.post_evict_recovery import PostEvictRecoveryGuard
from flagscale_agent.react.guard.knowledge_skill import KnowledgeSkillGuard
from flagscale_agent.react.guard.arg_type import ArgTypeGuard

from flagscale_agent.react.prompt_builder import PromptBuilder
from flagscale_agent.react.tool_executor import ToolExecutor, tool_display_summary

from flagscale_agent.react.judge import Judge
from flagscale_agent.react.commands import CommandHandler


# NOTE: there is deliberately NO internal default time budget. When the
# FLAGSCALE_AGENT_TIME_BUDGET_SEC env var is unset/unparseable/non-positive, no
# external harness is enforcing a wall, so _task_budget_stats() reports None and
# no budget figure is surfaced to the agent or the health judge. Fabricating a
# large default (e.g. 24h) would falsely signal abundant time and invite
# leisurely work — see _task_budget_stats for the full rationale.


# ── WorkerAgent ──────────────────────────────────────────────────────────────

def _detect_char_collapse(tail: str, min_run: int) -> bool:
    """Char-level collapse inside ONE line of the thinking stream.

    Fourth filler mode (measured, filter-js trial):
    the stream emitted a single line of 119,373 consecutive '0' bytes —
    122K of the 145KB log was one byte value. The line-window detector is
    structurally blind to this: it only evaluates on completed lines
    (`while "\n" in _intra_buf`), so one newline-free filler run never
    reaches the window. Scan the buffered tail of the CURRENT line for a
    monotone run of one byte >= min_run; such a run cannot be genuine
    reasoning (a proof names its terms; a payload names its delimiter).
    """
    if min_run <= 0 or not tail:
        return False
    if len(tail) < min_run:
        return False
    counts = Counter(tail)
    ch, _cnt = counts.most_common(1)[0]
    return _cnt >= min_run


def _detect_phrase_cycle(tail: str, tail_chars: int, distinct_max: int) -> bool:
    """Single-line filler CYCLE inside the thinking stream.

    Fifth filler mode: short filler phrases repeating with NO newline at all
    ("Go. OK. Let me run. Running. ..." over tens of KB). The line-window
    detector only evaluates completed lines, so a cycle that never emits
    "\\n" never reaches it; _detect_char_collapse needs a monotone run of ONE
    byte, which a multi-phrase cycle never produces. A 4096-char window of a
    real filler cycle repeats a tiny phrase set (<= 12 distinct bytes);
    genuine reasoning always names new terms — calibrated on 3 healthy
    Measured trials whose worst 4096-char window holds >= 65 distinct
    bytes. 0 disables via tail_chars.
    """
    if tail_chars <= 0 or not tail:
        return False
    if len(tail) < tail_chars:
        return False
    return len(Counter(tail)) <= distinct_max


def _intra_stream_update(buf: str, delta: str, lines: list, window: int,
                         distinct_max: int, min_run: int, tail_chars: int,
                         cycle_distinct_max: int):
    """One incremental update of the intra-stream degeneracy detectors.

    Consumes ONE thinking delta against the pending (newline-free) buffer.
    `lines` is the caller-owned rolling window of completed lines — mutated
    in place, because the line-window predicate needs the ACCUMULATED window
    across deltas (a fresh per-call list never reaches `window` lines and
    the mode-3 check would be dead — measured during integration).

    distinct_max governs the LINE window (mode 3); cycle_distinct_max
    governs the newline-free CYCLE window (mode 5) — two different
    calibrations, never conflate them (conflating them with the line value
    made mode 5 unreachable — measured during integration).

    Returns (buf, fired). fired: 0 none | 1 char-collapse |
    2 single-line phrase-cycle | 3 line-window repeat.
    """
    buf += delta
    keep = 4 * window + max(min_run, tail_chars)

    # Mode 4: monotone one-byte run, newline-free.
    if _detect_char_collapse(buf[-keep:], min_run):
        return buf[-keep:], 1
    # Mode 5: multi-phrase cycle with no newline at all.
    if _detect_phrase_cycle(buf[-tail_chars:], tail_chars,
                            cycle_distinct_max):
        return buf[-keep:], 2

    while "\n" in buf:
        ln, buf = buf.split("\n", 1)
        ln = " ".join(ln.split())[:200]
        if not ln:
            continue
        lines.append(ln)
        if len(lines) > window:
            del lines[:-window]
        if len(lines) >= window and len(set(lines)) <= distinct_max:
            return buf, 3
    # No newline pending: all detectors are tail-based, so trim the pending
    # line to the scan horizon (bounds memory on a long newline-free stream).
    return buf[-keep:], 0


def _run_single_shot_append_nudge(query, worker=False, resume=False):
    """Append the multi-agent nudge to a single-shot USER task.

    Only headless user-task runs get the nudge: worker contracts and parent
    resume messages are parent-authored text and must never be rewritten.
    Idempotent — a query already carrying the nudge is returned unchanged.
    """
    # [DISABLED]
    # if worker or resume or not query:
    #     return query
    # # Audit reviewers are parent-launched read-only auditors: the nudge tells
    # # them to fan out workers, which contradicts their single job (read the
    # # snapshot, append findings) and burned turns on planning to delegate.
    # if os.environ.get("FLAGSCALE_AUDIT_REVIEWER"):
    #     return query
    # if MULTI_AGENT_NUDGE_SUFFIX in query:
    #     return query
    # return f"{query}\n\n{MULTI_AGENT_NUDGE_SUFFIX}"
    return query


def _resolve_budget_sec_impl(config) -> float | None:
    """Resolve the injected wall-clock budget in seconds, or None.

    Module-level so every reader shares ONE definition — and so callers that
    hold only a bare config (unit tests build a SimpleNamespace) can use it.
    Reading it through an instance method tied `_task_budget_stats` to a helper
    that the test double does not have, turning a shared definition into a
    crash for every existing caller.

    Config field wins over the env var that an external harness injects.
    Returns None when nobody injected a wall (standalone/interactive) or when
    the value is unparseable/non-positive — the caller must stay silent rather
    than invent a deadline.
    """
    cfg_budget = getattr(config, "time_budget_sec", 0.0) or 0.0
    if cfg_budget and cfg_budget > 0:
        return float(cfg_budget)
    raw = os.environ.get("FLAGSCALE_AGENT_TIME_BUDGET_SEC", "").strip()
    if not raw:
        return None
    try:
        budget = float(raw)
    except (TypeError, ValueError):
        return None
    return budget if budget > 0 else None


class WorkerAgent:
    """Single agent class with composable Guard/Judge architecture.

    No Mixin inheritance. State that belongs to Guards is owned
    by Guard instances. All infrastructure is composed via __init__.
    """

    def __init__(self, config: AgentConfig,
                 # ── Shared infrastructure (for Orchestrator injection) ──
                 _provider=None, _tool_registry=None, _skill_manager=None,
                 _memory=None, _task_plan=None):
        self.config = config

        # ── Display policy (verbosity control) ──
        # Sync config → display module once; kernel.py and the streaming loop
        # consult display.thinking_enabled()/guard_advisory_enabled() with no
        # config plumbing. Defaults hide thinking + soft advisories (concise
        # output); enabling the policy restores the pre-policy display. Re-run
        # this same sync after a hot config reload (commands.py /reload config).
        self._sync_display_policy()

        # ── Infrastructure ──
        self.skill_manager = _skill_manager or SkillManager(config.skill_dirs)
        self.tool_registry = _tool_registry or ToolRegistry()

        # Knowledge system
        from flagscale_agent.knowledge import KnowledgeManager
        self._knowledge_manager = KnowledgeManager()

        # Nested session home: a worker's own session dir is a CHILD of its
        # parent's — <parent>/subagents/<task_id> — passed down through the spawn
        # env. Precedence: an explicit config.session_dir wins, then the
        # inherited env, then the global default root. Only the session dir
        # nests; memory/proposals stay global (they key on FLAGSCALE_HOME).
        from flagscale_agent.react.paths import get_sessions_root, get_memory_dir, get_proposals_dir
        self._session_id = (os.environ.get("FLAGSCALE_SESSION_ID")
                            or uuid.uuid4().hex[:8])
        sessions_root = (config.session_dir
                         or os.environ.get("FLAGSCALE_SESSION_ROOT")
                         or get_sessions_root())
        session_dir = os.path.join(sessions_root, self._session_id)
        os.makedirs(session_dir, exist_ok=True)
        self._session_dir = session_dir
        self._sessions_root = sessions_root
        # Concurrency guard: a session dir is single-owner state (every save
        # rewrites conversation.json/full.json wholesale, swap_store keys by
        # external index, plans/active.yaml is one pointer). Take the lock
        # BEFORE anything reads or writes the directory; the fresh uuid makes
        # a collision here essentially impossible, but the check is cheap and
        # turns a silent corruption into a loud error if it ever happens.
        try:
            self._session_lock_fd = acquire_session_lock(session_dir)
        except SessionLockedError as e:
            raise RuntimeError(
                f"new session directory is unexpectedly locked "
                f"(existing content at {session_dir}?): {e}"
            ) from e


        # Provider and history must be created before ContextManager
        if not config.api_key:
            raise ValueError(
                "API key not found. Set ANTHROPIC_AUTH_TOKEN, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
            )
        self.provider = _provider or get_provider(
            config.provider, config.model, config.api_key,
            config.base_url, config.max_output_tokens,
            thinking_budget=config.thinking_budget,
            temperature=config.temperature,
        )

        self.history = HistoryManager(max_context_tokens=config.max_context_tokens)

        # Swap store for context management V3 (evict/recall)
        from flagscale_agent.react.swap_store import SwapStore
        from flagscale_agent.react.context_manager import ContextManager
        self.context_manager = ContextManager(
            history=self.history,
            swap_store=SwapStore(os.path.join(session_dir, "swap_store")),
        )

        memory_dir = get_memory_dir()
        self.memory = _memory or Memory(memory_dir)

        plan_dir = os.path.join(session_dir, "plans")
        self.task_plan = _task_plan or TaskPlan(plan_dir)
        # Wire the SAME resolved wall the guards read into the plan's time
        # ledger, so every plan_status/summary/prompt injection can show the
        # agent its own estimated-vs-actual-vs-remaining account. Resolved via a
        # turn-independent helper (NOT _task_budget_stats, which dereferences
        # self._turn_start — defined further down __init__, so calling it here
        # would raise and the ledger would silently stay empty).
        try:
            self.task_plan.set_budget_sec(self._resolve_budget_sec())
        except Exception:
            # A broken/absent budget source must NEVER take the agent down: the
            # ledger degrades to "no budget", which is the safe direction (no
            # fabricated deadline).
            pass

        # Global, cross-session improvement-proposal registry. Lives outside the
        # per-session dir on purpose: an unreviewed proposal raised in one
        # session must resurface at a later session's wrap-up. This is what the
        # wrap-up HARNESS GAP item reads to re-report unanswered proposals.
        self.proposals = ProposalRegistry(get_proposals_dir())

        if not _tool_registry:
            self._register_tools()

        # ── Command handler ──
        self._command_handler = CommandHandler(self)

        # ── Prompt builder ──
        self._prompt_builder = PromptBuilder(self.skill_manager)

        # ── Tool executor ──
        self._tool_executor = ToolExecutor(self)

        # ── Composed components ──
        self.judge = Judge(self.provider)
        self._loaded_skills: set[str] = set()

        self._init_runtime_state()
        atexit.register(self._atexit_hook)
        self._install_signal_handlers()

    def _init_runtime_state(self):
        """Initialize mutable per-session state. Called from __init__.

        Extracted to keep __init__ focused on dependency wiring.
        Can be re-called for tests or worker resets.
        """
        self.turn_count: int = 0
        self._session_input_history: list[str] = []  # All user inputs in this session
        self._interrupted: bool = False
        self._last_tool_calls_deque = deque(maxlen=5)
        self._turn_iteration_count: int = 0

        self._total_iterations: int = 0
        self._original_user_task: str = ""
        self._session_start: float = time.time()
        # Last periodic (intra-turn) conversation checkpoint. 0 means "not yet",
        # so the first tool callback after start takes a checkpoint immediately
        # rather than waiting a full interval.
        self._last_periodic_save_at: float = 0.0
        self._periodic_save_thread = None
        self._periodic_save_payload: dict = {}
        # Wall-clock start of the CURRENT turn. Re-stamped at the top of every
        # _react_loop so task-budget accounting resets per turn (interactive mode
        # runs many turns over a long-lived session; only the current turn's
        # elapsed time is meaningful against a per-task budget). In single-shot
        # mode a turn == the whole session, so this coincides with _session_start.
        # Initialized here so it is always set even before the first turn.
        self._turn_start: float = self._session_start
        self._session_input_tokens: int = 0
        # Cumulative count of messages evicted this session (dashboard gauge).
        self._evict_count: int = 0
        self._session_output_tokens: int = 0


        self._last_checkpoint_tokens: int = 0
        self._last_tool_call: tuple | None = None
        self._tool_call_cache: dict[tuple, str] = {}

        self._streaming_in_code_block: bool = False
        self._last_compaction_count: int = 0
        self._recent_iters: list[dict] = []

        self._refresh_system_prompt()

        # ── Initialize Kernel ──
        self._kernel = self._build_kernel()

    def _build_kernel(self):
        """Build AgentKernel with injected dependencies."""
        from flagscale_agent.react.kernel import AgentKernel, KernelDeps
        from flagscale_agent.react.guard import GuardRegistry

        guard_registry = GuardRegistry()
        # Register native guards - all guards registered unconditionally
        guard_registry.register(ArgTypeGuard(tool_registry=self.tool_registry))
        # StartupGuard runs FIRST (priority=5) — the START phase of the
        # three-phase framework. Its ordered pipeline gates real work:
        # BackupPhase (back up irreplaceable inputs before the 1st shell) →
        # NetworkProbePhase (lightweight probe before the 1st heavy net op,
        # single-shot only) → ResearchPhase (one research pass before real work,
        # single-shot only). Replaces the standalone BackupGuard.
        # DISABLED: the ordered startup pipeline (backup/probe/research) gates the
        # first shell call and costs a full turn per phase without measurably
        # improving outcomes. Comment out to re-enable; nothing else depends on it.
        # from flagscale_agent.react.guard.startup import StartupGuard
        # self._startup_guard = StartupGuard()
        # guard_registry.register(self._startup_guard)
        from flagscale_agent.react.guard.compile_redirect import CompileRedirectGuard
        guard_registry.register(CompileRedirectGuard())
        # NetAwarenessGuard: inject-only advisory after any shell command that
        # acquires over the network (install/clone/pull/download). The agent is
        # told a network step can fail / be slow / be path-dependent, and that
        # measuring is bounded and skippable; it decides what to do. No hostname,
        # no mirror, no memory key, no fixed seconds — see the module docstring.
        from flagscale_agent.react.guard.net_awareness import NetAwarenessGuard
        guard_registry.register(NetAwarenessGuard())
        # EnvProbeGuard: inject-only advisory the FIRST time a tool result shows
        # a missing module (ModuleNotFoundError / No module named). The failure it
        # exists for: an agent probes ONE interpreter, concludes "this container
        # has no torch", skips runtime verification, and ships code that crashes
        # on a defect one real run would have caught. The trigger is
        # the real result (kernel passes tool_result), never a guess at the
        # command's shape. Never blocks; fires once per session.
        from flagscale_agent.react.guard.env_probe import EnvProbeGuard
        guard_registry.register(EnvProbeGuard())
        guard_registry.register(ShellSafetyGuard())
        guard_registry.register(KillSafetyGuard())
        # VcsBackupGuard: targeted block on destructive git ops (checkout --,
        # reset --hard, clean -f, stash drop/clear, ...) — protects uncommitted
        # work from irreversible loss (e.g. a checkout discarding a patch).
        from flagscale_agent.react.guard.vcs_backup import VcsBackupGuard
        guard_registry.register(VcsBackupGuard())
        # IpPortGuard: post-check advisory when a shell command touches an IP
        # literal or an SSH-family port flag. IPs and ports are a proven
        # hallucination hotspot (two host segments, three SSH port roles) — the
        # inject-only reminder pushes verification against the authoritative
        # memory fact and on-disk hostfile instead of recall. Never blocks.
        from flagscale_agent.react.guard.ip_port import IpPortGuard
        guard_registry.register(IpPortGuard())
        # ResourceProbeGuard: fresh inject on EVERY command that sizes
        # parallelism (nproc/-jN/workers) or launches a background job. Host
        # observation signals (nproc, /proc/meminfo) have repeatedly been
        # mistaken for the slice's actual ceiling inside containers — the
        # structured profile anchors CONSTRAINT signals (cgroup cpu.max /
        # cpuset / memory / pids) with per-field source, and advertises the
        # step-ladder fallback when no constraint is readable. Never blocks.
        from flagscale_agent.react.guard.resource_probe import ResourceProbeGuard
        guard_registry.register(ResourceProbeGuard())
        # LongTimeShellGuard: block long foreground sleep/timeout (>30s) on
        # non-background shell calls. The agent has repeatedly burned minutes
        # on `sleep 180`-style foreground waits instead of backgrounding the
        # job and polling shell_jobs — the guard forces the doctrine at the
        # right layer (block+override), background=true passes freely.
        from flagscale_agent.react.guard.longtimeshell import LongTimeShellGuard
        guard_registry.register(LongTimeShellGuard())
        # SleepSpacingGuard: post-inject on rapid-fire short-sleep probes.
        # LongTimeShellGuard blocks >30s foreground sleeps, which taught the
        # agent to chain `sleep 28; <same probe>` rounds — polling in costume,
        # one full LLM iteration each. This guard pattern-nudges that shape
        # (post-only, never blocks; background waits and single >=60s sleeps
        # stay legitimate).
        from flagscale_agent.react.guard.sleep_spacing import SleepSpacingGuard
        guard_registry.register(SleepSpacingGuard())
        # ActuallyRecheckGuard: post-inject when the CURRENT iteration's
        # REASONING contains "Actually" (a reversal point). Purely literal
        # detection — the harness does not try to judge whether the reversal
        # was right; that is the agent's own call. Cost is bounded per LLM
        # iteration via len(ctx.messages) dedup.
        from flagscale_agent.react.guard.actually_recheck import ActuallyRecheckGuard
        guard_registry.register(ActuallyRecheckGuard())
        # FirstArtifactGuard: REMOVED. The guard's judgement source is a
        # delivery path it INFERS by parsing the task text, so its block message
        # is wrong whenever the inference is wrong or absent — e.g. it fires on a
        # grading path inherited from a plan TEMPLATE (a literal
        # '<batch>/<task>__*' glob) while the real task is an analysis with no
        # such path. A harness mechanism that is complex AND easy to get wrong
        # should be deleted, not patched. The failure mode it targeted (reasoning
        # with no artifact write) is better served by the prompt-level delivery
        # doctrine than by a text-inference gate.

        # Reliability guards (P7)

        guard_registry.register(ContextPressureGuard(
            working_window_tokens=self.history.working_window if self.history else 0
        ))
        self._plan_guard = PlanGuard(task_plan=self.task_plan)
        guard_registry.register(self._plan_guard)

        # Plan enforcement guard
        from flagscale_agent.react.guard.plan_update import PlanUpdateGuard
        guard_registry.register(PlanUpdateGuard(task_plan=self.task_plan))
        guard_registry.register(TrainingMonitorGuard())
        guard_registry.register(PackageSearchGuard())
        guard_registry.register(FindGuard())
        guard_registry.register(ShellJobsWaitGuard())

        guard_registry.register(UnitTestGuard())
        # KnowledgeIndexGuard (always active, inject-only): editing a knowledge
        # doc shifts the line numbers cached in indexes/<group>.idx, so
        # load_knowledge would read the wrong lines. Reminds to regenerate the
        # index after such an edit. Mirrors UnitTestGuard. Never blocks.
        guard_registry.register(KnowledgeIndexGuard())
        # PostEditFarEndGuard (always active, inject-only): after EVERY successful
        # write_file/edit_file, remind the agent to verify the FAR end — valid-for-
        # type on the edited file, the consumer's read path, and (for agent source)
        # that the live process still runs old code until /reload. Generic across
        # file types, unlike UnitTestGuard. Never blocks.
        #
        # session_dir_fn: BEFORE the inject is emitted the guard writes this
        # session's reasoning to <session_dir>/thinking_log.md and the inject
        # points at that path. The far-end block demands the agent point at the
        # EARLIER turn where each decision was made — a demand it had no route to
        # perform (reasoning is not in the visible history). Callable, not a
        # snapshot, because resume rebinds the session dir.
        guard_registry.register(
            PostEditFarEndGuard(session_dir_fn=lambda: self._session_dir))
        # DeliverableSurvivalGuard (always active, inject-only): after a
        # destructive command (rm/mv/kill/pkill/git clean/reset --hard/
        # truncate) actually executed, demand a re-verification that the
        # task's deliverables still exist at their delivery paths — a
        # self-kill or an overbroad rm destroys verified state while the
        # agent's belief in it survives. Never
        # blocks.
        # DISABLED: self-exciting inject loop. Its _DESTRUCTIVE_RE matches the
        # harmless `rm -rf __pycache__` that the agent appends to every
        # self-check command, so each injection ("re-verify survival NOW:
        # ls -la ...") is answered by a command that ALSO contains
        # `rm -rf __pycache__` -> re-armed forever. The loop, not the agent's
        # choice, is what keeps the Turn from ending.
        # guard_registry.register(DeliverableSurvivalGuard())
        # NOTE: CompletionArtifactGate was REMOVED after measurement. It tried to
        # enumerate task-named "artifact" paths by regex over the task statement
        # and block [TASK_COMPLETE] until each was observed. Two independent
        # reviews killed it: (1) its extractor could not separate INPUT paths
        # from OUTPUT paths deterministically, so its coverage number described
        # a construction next to the real one; (2) a tool result reading
        # "No such file or directory" counted as an observation, so the gate
        # discharged itself on exactly the failure it existed to catch. A regex
        # over natural language cannot enumerate what a task wants produced —
        # the real defect behind "said done, scored 0" is failing to understand
        # the task's actual goal and its traps, which no path-pattern gate fixes.
        # SystemPromptRemindGuard (always active, inject-only): at every
        # completion DECLARATION (plan_update step_done / batch-with-done /
        # complete) inject a four-question pointer back to the doctrine already
        # in the system prompt — protocol walked?, delivered bytes read?,
        # recorded observation verbatim?, next action crossing a self-authored
        # negative constraint? Fires per declaration, no cooldown: the risk it
        # targets (self-confirmation at the moment of claiming done) recurs at
        # every declaration. Pointer-only, never a paraphrase of the doctrine.
        # Never blocks.
        # Three-part scientific self-review beat: (1) re-read the system prompt,
        # (2) did you actually get it right, (3) does what you think match what
        # you did. Pointer-only, never a paraphrase of the doctrine.
        # Never blocks anything except the first submission of a declaration.
        # DISABLED: pure overhead in practice — original code kept, one line to
        # restore.
        # guard_registry.register(SystemPromptRemindGuard())
        # PollSpacingGuard (always active, inject-only): after consecutive
        # poll_tasks/dispatch_many rounds that return not-ready with nothing in
        # between, nudge toward real work between looks (or one bounded sleep)
        # instead of back-to-back bare polling — each empty round is a full LLM
        # iteration spent re-reading the same tokens. Never blocks.
        guard_registry.register(PollSpacingGuard())
        # WriteParamLossGuard (always active, inject-only): when an executed
        # write_file returns the registry's missing-content error, explain the
        # parallel-batch truncation cause and the solo-resend fix — the raw
        # error names the symptom but not the cause. Never blocks.
        from flagscale_agent.react.guard.write_param_loss import WriteParamLossGuard
        guard_registry.register(WriteParamLossGuard())
        # Memory discipline guard (always active)
        guard_registry.register(MemoryDisciplineGuard())
        # Memory post-check guard (always active, inject-only): reconciles the
        # moment a memory_read/write succeeds — the write/read is not "done"
        # until the agent checks for duplicate keys, temp-vs-durable, staleness.
        guard_registry.register(MemoryPostCheckGuard())
        # Time-budget awareness guard: injects escalating wall-clock advisories
        # (50/75/90%) so the agent itself — not just the health judge — reacts to
        # cumulative task time. Silent when no concrete wall was injected.
        guard_registry.register(TimeBudgetGuard(stats_fn=self._task_budget_stats))
        # Progress-order guard: at 25%/50% wall-clock budget spent, block (overridable)
        # once per turn to force a write-through / first-e2e checkpoint.
        # guard_registry.register(FirstE2eRunGuard(stats_fn=self._task_budget_stats, task_text_fn=lambda: self._mech_original_task()))
        # Reviewer deadline guard (always active, budget-aware): hard-stops
        # review waiting that would otherwise eat the tail of the enforced
        # wall-clock budget — 2 not-ready polls of the same reviewer-class task
        # near the deadline refuse the next poll (adjudicate from evidence
        # already held); far from the deadline it stays fully silent.
        # DISABLED: reviewer-related guards suspended.
        # guard_registry.register(ReviewerDeadlineGuard(stats_fn=self._task_budget_stats))
        # Reviewer feedback guard (completion-time gate): a reviewer-class child
        # this session spawned that is still un-adjudicated blocks text-only
        # [TASK_COMPLETE] — poll_tasks(check) it and fold its findings in first,
        # or override naming the reviewer task_id. Reads the per-session spawn
        # registry (spawn.record_spawn); the global ledger cannot scope to this
        # closing session. See guard/reviewer_feedback.py.
        # from flagscale_agent.react.guard.reviewer_feedback import (
        #     ReviewerFeedbackGuard)
        # guard_registry.register(ReviewerFeedbackGuard(
        #     session_dir_fn=lambda: self._session_dir))
        # Reviewer audit guard: at every completion declaration, snapshot the
        # transcript and dispatch an INDEPENDENT reviewer to compare it against
        # the doctrine; unread findings block the next call once. The reviewer
        # is one long-lived worker session (resumed across audits), so it keeps
        # its own context instead of re-deriving it. Disabled inside a reviewer
        # (env stamp) so an audit never spawns an audit of itself.
        # DISABLED: reviewer-related guards suspended.
        # from flagscale_agent.react.guard.reviewer_audit import (
        #     ReviewerAuditGuard, make_spawn_fn)
        # self._audit_guard = ReviewerAuditGuard(
        #     session_dir_fn=lambda: self._session_dir,
        #     spawn_fn=make_spawn_fn(session_dir_fn=lambda: self._session_dir),
        #     stats_fn=self._task_budget_stats,
        #     enabled_fn=lambda: not os.environ.get("FLAGSCALE_AUDIT_REVIEWER"),
        # )
        # guard_registry.register(self._audit_guard)
        # Post-evict recovery guard (always active)
        guard_registry.register(PostEvictRecoveryGuard())
        # Knowledge-first guard (always active, inject-only)
        self._knowledge_guard = KnowledgeSkillGuard()
        guard_registry.register(self._knowledge_guard)
        # PRIOR / POSTERIOR separation guard (always active, inject-only).
        # Cadenced (every 5 executed non-meta tool calls) rather than tied to a
        # budget rung: the failure it addresses is a per-decision substitution
        # of an assumption for evidence, and the 25%/50% budget rungs that used
        # to carry this text were measured at 0/2 uptake — they arrive once,
        # far from the decision, inside a 6-bullet block. Its text is SHORT on
        # purpose; the long form lives in the prompt.
        from flagscale_agent.react.guard.prior_posterior import PriorPosteriorGuard
        self._prior_posterior_guard = PriorPosteriorGuard()
        guard_registry.register(self._prior_posterior_guard)
        # Verification discipline guard — retired: its module was deleted as dead
        # code (the registration line had been commented out, and its field gates
        # are all retired). The step_done evidence gate is carried by the plan's
        # fixed Review step (tools/plan_create.py).

        deps = KernelDeps(
            provider=self.provider,
            history=self.history,
            tool_registry=self.tool_registry,
            judge=self.judge,
            guard_registry=guard_registry,
            config=self.config,
            display=display,
            get_schemas_fn=self._get_all_schemas,
            inject_message_fn=self._inject_message,
            append_advisory_fn=self._append_advisory,
            append_tool_results_fn=self._append_tool_results,
            format_tool_result_fn=self.provider.format_tool_result,
            execute_tools_fn=self._execute_tools,
            is_context_limit_error_fn=self._is_context_limit_error,
            call_llm_fn=self._call_llm_stream,
            task_plan=self.task_plan,
            time_budget_stats_fn=self._task_budget_stats,
            on_response_fn=self._on_kernel_response,
            on_tool_results_fn=self._on_kernel_tool_results,
        )
        return AgentKernel(deps)

    # ── Initialization helpers ───────────────────────────────────────────────

    def _register_tools(self):
        # Core file and shell tools
        self.tool_registry.register(ReadFileTool())
        self.tool_registry.register(WriteFileTool())
        self.tool_registry.register(EditFileTool())
        # Vision: let the model LOOK at an image instead of inferring it.
        self.tool_registry.register(ReadImageTool())
        # Ten independent readings of the task statement. Registered as a real
        # tool so the agent can re-read the statement through a chosen subset of
        # viewpoints at any point. The statement text is filled in per run (see
        # _auto_read_task_statement) — at construction time this process does not
        # yet know what the statement is.
        #
        # Registered ONLY when the feature is enabled. The schema entry costs
        # bytes on EVERY request, so an unconditional registration would change
        # the request body of runs that never opted in and break the
        # "unset = identical to before" property this feature depends on.
        self._task_statement_readers = None
        # Blind-spot region injected into the system prompt (slim reader mode).
        # Empty string = feature off or no blind spot found, so the region never
        # renders and a run that did not opt in is byte-identical to before.
        self._blindspot_block = ""
        # Background blind-spot read state (non-blocking spawn, adopted at the
        # next turn boundary — see _auto_read_blindspots(background=True)).
        self._blindspot_thread_result = None
        self._blindspot_thread_done = False
        if self._readers_enabled():
            self._task_statement_readers = TaskStatementReadersTool(
                provider=self.provider
            )
            self.tool_registry.register(self._task_statement_readers)
        _shell_tool = ShellTool(
            remind_interval=self.config.shell_remind_interval,
            env=self.config.shell_env,
            health_judge_fn=self._health_judge,
            auto_detach_grace_secs=self.config.shell_auto_detach_grace_secs,
        )
        self.tool_registry.register(_shell_tool)
        # Background-job control tool: poll/wait/list/kill jobs started with
        # shell(background=true) or auto-detached from the monitor loop. Wire the
        # SAME health judge + the ShellTool instance's history/resource helpers
        # so a backgrounded job that later hangs is caught by the same liveness
        # logic (and gets the same judge context) the synchronous monitor uses.
        self.tool_registry.register(
            ShellJobsTool(
                health_judge_fn=self._health_judge,
                history_fn=_shell_tool._build_history_str,
                resources_fn=_shell_tool._detect_resources,
            )
        )
        
        # Knowledge and skill tools
        self.tool_registry.register(LoadSkillTool(self.skill_manager))
        self.tool_registry.register(LoadKnowledgeTool(self._knowledge_manager))
        
        # Memory and plan tools
        from flagscale_agent.react.tools.memory_write import MemoryWriteTool
        from flagscale_agent.react.tools.memory_read import MemoryReadTool
        from flagscale_agent.react.tools.memory_list import MemoryListTool
        from flagscale_agent.react.tools.plan_create import PlanCreateTool
        from flagscale_agent.react.tools.plan_update import PlanUpdateTool
        from flagscale_agent.react.tools.plan_status import PlanStatusTool
        from flagscale_agent.react.tools.recall_search import RecallSearchTool
        from flagscale_agent.react.tools.thinking_search import ThinkingSearchTool
        self.tool_registry.register(MemoryWriteTool(self.memory, self._session_id, task_plan=self.task_plan))
        self.tool_registry.register(MemoryReadTool(self.memory))
        self.tool_registry.register(MemoryListTool(self.memory))
        self.tool_registry.register(ProposalTool(self.proposals, self._session_id))
        self.tool_registry.register(PlanCreateTool(self.task_plan, self._session_id))
        self.tool_registry.register(PlanUpdateTool(self.task_plan))
        self.tool_registry.register(PlanStatusTool(self.task_plan))
        self.tool_registry.register(RecallSearchTool(self._session_dir))
        # Reasoning-log search. Pass a callable for the same reason as
        # DirectiveTool below: resume rebinds self._session_dir, and the log
        # lives in whichever dir is current.
        self.tool_registry.register(ThinkingSearchTool(lambda: self._session_dir))
        # User directives (Do / Do NOT block on the dashboard). Registered next
        # to the memory tools because the agent must choose between them: a
        # user ORDER goes here (rendered every turn, not overrulable), while the
        # agent's own finding goes to memory (retrieved on demand).
        from flagscale_agent.react.tools.directive import DirectiveTool
        # Pass a callable, not a snapshot: resume rebinds self._session_dir.
        self.tool_registry.register(DirectiveTool(lambda: self._session_dir))
        
        # Web and infrastructure tools
        self.tool_registry.register(WebFetchTool(proxies=self._build_proxies()))
        self.tool_registry.register(FlagScaleTrainMonitorTool(classify_fn=self._judge_confirm))
        self.tool_registry.register(InspectCheckpointTool())
        
        # Context management tools
        self.tool_registry.register(EvictTool())
        self.tool_registry.register(RecallTool())

        # Hard reset - LLM-initiated full context reset
        from flagscale_agent.react.tools.hard_reset import HardResetTool
        self.tool_registry.register(HardResetTool(self))

        # ── Multi-agent: spawn a worker ──────────────────────────────────────
        # spawn_worker is always registered: its OWN execute() refuses when the
        # env carries FLAGSCALE_TASK_ID, so a worker holding the tool can
        # never use it — the refusal is the invariant, not the registry.
        self.tool_registry.register(SpawnWorkerTool(session_dir=self._session_dir))
        # resume_child is the parent<->child dialogue channel: continue a
        # REJECTED/FAILED child (or, by adopting a dead-parent orphan, a
        # descendant) WITH A MESSAGE. Registered unconditionally like spawn —
        # a worker at depth>=1 IS a parent of its own children and must resume
        # them; authorization (caller task id, adoption-when-parent-dead) is the
        # gate, not the registry.
        self.tool_registry.register(ResumeChildTool(session_dir=self._session_dir))
        # report_result is the worker-side ONLY added tool; register it iff we
        # are a worker, so the parent's tool surface does not grow.
        if is_worker():
            self.tool_registry.register(ReportResultTool())
        # ── Multi-agent: reunite / poll ─────────────────────────────────────
        # poll_tasks is the PARENT-side reunite tool (acceptance re-run). Only
        # the parent judges workers, so a worker never gets it.
        if not is_worker():
            self.tool_registry.register(PollTasksTool())
        # ── Multi-agent: parent fan-out ─────────────────────────────────────
        # dispatch_many is the PARENT-side fan-out dispatcher: N workers,
        # bounded concurrency, reunite by POINTER records (never worker text).
        # ASYNC by default: it starts the fan-out on a background thread and
        # returns a dispatch_id at once; the parent polls with action='poll'
        # until state='complete' (wait=true = legacy blocking mode).
        # Parent-only — a worker cannot fan out.
        if not is_worker():
            self.tool_registry.register(
                DispatchManyTool(session_dir=self._session_dir))

    def _build_proxies(self) -> dict[str, str]:
        proxies = {}
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            val = os.environ.get(var)
            if val:
                proxies[var.lower()] = val
        return proxies

    def _sync_display_policy(self):
        """Push the display verbosity policy from config into the display module.

        kernel.py and the streaming loop read display.thinking_enabled() /
        display.guard_advisory_enabled() with no config plumbing, so the policy
        lives in the display module. Called at construction AND after a hot
        config reload (commands.py /reload config), so a config edit takes
        effect without a process restart.
        """
        from flagscale_agent.react import display as _display_mod
        _display_mod.set_policy(
            show_thinking=self.config.show_thinking,
            show_guard_advisory=self.config.show_guard_advisory,
            show_guard_block=self.config.show_guard_block,
        )

    # ── System prompt ────────────────────────────────────────────────────────

    def _refresh_system_prompt(self, memory_context: str = "",
                               plan_context: str = "", bump_turn: bool = True):
        tool_names = [t.name for t in self.tool_registry.all_tools()]
        # Feed the runtime gauges to the dashboard before each rebuild.
        try:
            self._prompt_builder.runtime_stats = {
                "evict_count": self._evict_count,
                "budget": self._task_budget_stats(),
                # Pure stopwatch for THIS turn (seconds since _turn_start), shown
                # when no external deadline exists. It is NOT a budget: the
                # dashboard renders it as "elapsed" only, and the budget guards
                # keep reading _task_budget_stats (None -> silent) — so this never
                # fabricates a deadline nor wakes a guard.
                "turn_elapsed": max(0.0, time.time() - self._turn_start),
            }
        except Exception:
            pass  # dashboard degrades to existing lines, never crashes the turn
        self._prompt_builder.refresh(
            history=self.history,
            active_skill_content={},
            shared_storage_paths=getattr(self, "_shared_storage_paths", []),
            memory_context=memory_context,
            plan_context=plan_context,
            tool_names=tool_names,
            session_dir=self._session_dir,
            blindspot_block=getattr(self, "_blindspot_block", ""),
            bump_turn=bump_turn,
        )

    # ── Health judge (delegates to unified Judge) ───────────────────────────

    def _health_judge(self, command: str, recent_output: str, elapsed: str,
                      output_changed: bool = True, stall_count: int = 0,
                      activity: str = "", command_history: str = "",
                      container_resources: str = "", health_advisory: str = "",
                      **_ignored) -> dict:
        # The shell monitor loop forwards richer context (command_history,
        # container_resources, health_advisory). Accept and forward the fields
        # judge.health understands; **_ignored absorbs any future field the
        # loop adds without breaking this call (a mismatch here silently
        # disables the whole LLM judge, since the bounded worker swallows the
        # TypeError and returns None).
        expectation = self._current_expectation_anchor()
        return self.judge.health(
            command, recent_output, elapsed, output_changed, stall_count,
            expectation=expectation, activity=activity,
            command_history=command_history,
            container_resources=container_resources,
            task_budget=self._task_budget_summary(),
        )

    def _resolve_budget_sec(self) -> float | None:
        """Resolve the injected wall-clock budget in seconds, or None.

        Turn-INDEPENDENT on purpose: the plan's time ledger needs the budget at
        construction time, before `_turn_start` exists, so this helper must not
        touch any per-turn state. `_task_budget_stats` delegates here so both the
        guards and the ledger read ONE definition and cannot drift apart.

        Returns None when nobody injected a wall (standalone/interactive) or when
        the value is unparseable/non-positive — in those cases the caller must
        stay silent rather than invent a deadline.
        """
        return _resolve_budget_sec_impl(self.config)

    def _task_budget_stats(self) -> dict | None:
        """Resolve the per-turn wall-clock budget as structured numbers.

        Returns a dict {elapsed, budget, remaining, pct} (all floats/seconds)
        ONLY when a concrete per-turn wall exists, from either source (config
        field time_budget_sec, e.g. via --time-budget-sec, takes precedence over
        the env var FLAGSCALE_AGENT_TIME_BUDGET_SEC that an external harness
        injects). Returns None otherwise.

        Design: the tb-adapter always exports this env to the value it actually
        enforces via asyncio.wait_for (the real harbor wall, or its own concrete
        fallback). The ONLY case where the env is unset is a standalone /
        interactive run with NO external time enforcement — there, a real
        deadline does not exist, so we must NOT fabricate one. In particular we
        deliberately do NOT fabricate a large code-uniformity default (e.g.
        24h): reporting that as a "budget" would tell the agent (and the health
        judge) it has abundant time and invite it to work leisurely. Unset /
        unparseable / non-positive env => None => no budget
        reporting anywhere (the health prompt stays byte-identical to the
        no-budget version, and the TimeBudgetGuard stays silent).

        Elapsed is measured from the CURRENT turn's start (self._turn_start,
        re-stamped each _react_loop), not from session start: an interactive
        session may span many turns over hours, and only the active turn's time
        is meaningful against a per-task budget. In single-shot mode a turn is
        the whole session, so the two coincide.
        """
        # Config field (e.g. via --time-budget-sec) takes precedence; fall back
        # to the env var that an external harness injects. Either source carries
        # the same meaning: a per-turn wall-clock budget that drives time
        # warnings + wrap-up (it is NOT a hard kill on its own).
        budget = _resolve_budget_sec_impl(self.config)
        if budget is None:
            return None
        elapsed = max(0.0, time.time() - self._turn_start)
        remaining = budget - elapsed
        pct = (elapsed / budget) * 100.0 if budget else 0.0
        # Read the kernel's LIVE per-turn iteration count: _turn_iteration_count
        # is only assigned after run_turn() returns, so inside the turn it is
        # always 0 and a consumer would silently fall back (the same inert-mechanism
        # trap as a never-accumulating counter). Fall back to the post-turn value
        # when no kernel is wired (unit tests).
        rounds = 0
        _kernel = getattr(self, "_kernel", None)
        if _kernel is not None and hasattr(_kernel, "iterations_live"):
            rounds = int(getattr(_kernel, "iterations_live", 0) or 0)
        if rounds <= 0:
            rounds = int(getattr(self, "_turn_iteration_count", 0) or 0)
        return {
            "elapsed": elapsed,
            "budget": budget,
            "remaining": remaining,
            "pct": pct,
            # Rounds spent so far THIS turn. Consumers derive the turn's own
            # cost-per-action (elapsed/rounds) instead of assuming one: a
            # percentage alone cannot say how many actions are left, and the
            # harness spends very different wall per round across models.
            "rounds": rounds,
        }

    def _task_budget_summary(self) -> str:
        """Free-text summary of cumulative wall-clock vs the injected budget.

        Returns "" when no concrete wall was injected (see _task_budget_stats),
        so the health prompt stays byte-identical to the no-budget version and
        no 24h-default figure ever leaks to the judge. When a real wall exists,
        reports elapsed-since-turn-start, the total, percent used and remaining.
        """
        stats = self._task_budget_stats()
        if stats is None:
            return ""

        def _fmt(sec: float) -> str:
            sec = int(max(0.0, sec))
            m, s = divmod(sec, 60)
            h, m = divmod(m, 60)
            if h:
                return f"{h}h{m:02d}m"
            return f"{m}m{s:02d}s"

        return (
            f"cumulative task time elapsed {_fmt(stats['elapsed'])} of total budget "
            f"{_fmt(stats['budget'])} ({stats['pct']:.0f}% used, "
            f"~{_fmt(stats['remaining'])} remaining)"
        )

    def _current_expectation_anchor(self) -> str:
        """Assemble an expectation anchor from the active plan's current step.

        The anchor is whatever the agent declared for the step it is executing —
        its title, scratchpad notes, and acceptance criteria. This is where the
        agent states intent BEFORE acting, so the health judge can test the live
        run against it. Returns "" when there is no active plan or no in-progress
        step, which keeps health monitoring in its generic no-anchor mode.
        """
        try:
            plan = self.task_plan.get_active()
        except Exception:
            return ""
        if not plan:
            return ""
        steps = plan.get("steps") or []
        # Prefer the step currently marked "doing"; fall back to the first
        # pending step so the anchor still reflects imminent intent.
        current = next((s for s in steps if s.get("status") == "doing"), None)
        if current is None:
            current = next((s for s in steps if s.get("status") == "pending"), None)
        if current is None:
            return ""
        parts = []
        title = (current.get("title") or "").strip()
        if title:
            parts.append(f"Current step: {title}")
        notes = (current.get("notes") or "").strip()
        if notes:
            parts.append(f"Notes: {notes}")
        acceptance = current.get("acceptance") or []
        if acceptance:
            joined = "; ".join(str(a).strip() for a in acceptance if str(a).strip())
            if joined:
                parts.append(f"Acceptance: {joined}")
        return "\n".join(parts)

    def _judge_confirm(self, category: str, matched_text: str, context: str = "") -> bool:
        return self.judge.classify(category, {"text": matched_text, "context": context}, default=True)

    # ── Atexit ──────────────────────────────────────────────────────────────

    def _atexit_hook(self):
        try:
            self._save_conversation(completed=False)
        except Exception:
            pass

    def _install_signal_handlers(self):
        """Persist the trajectory on termination signals.

        atexit does NOT run on SIGTERM (default disposition terminates the
        process without stack unwinding, so no atexit and no finally:) nor on
        SIGKILL. Harbor / Terminal-Bench enforces timeouts by sending SIGTERM
        first, then SIGKILL after a grace period. SIGKILL is uncatchable, but
        SIGTERM is — installing a handler lets us flush conversation/memory to
        disk before the process dies, covering the common timeout case.

        signal.signal() only works on the main thread; in worker threads or
        embedded contexts it raises ValueError, which we swallow (atexit +
        the single-shot finally: still apply there).
        """
        def _handler(signum, frame):
            try:
                self._save_conversation(completed=False)
            except Exception:
                pass
            # Reap any still-running background shell jobs so a timeout kill
            # does not leave orphaned build/train processes behind.
            try:
                from flagscale_agent.react.tools.shell import _JOB_REGISTRY
                _JOB_REGISTRY.cleanup_all()
            except Exception:
                pass
            # Restore the default disposition and re-raise so the process
            # exits with the correct signal status instead of swallowing the
            # termination request.
            try:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
            except Exception:
                # Last resort: exit with the conventional 128+signum code.
                os._exit(128 + signum)

        for _sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(_sig, _handler)
            except (ValueError, OSError):
                # Not on the main thread, or signal unsupported on this
                # platform — rely on atexit / finally fallbacks instead.
                pass

    def _save_conversation(self, completed: bool = False, session_summary: str = None):
        if not self.history.messages:
            return
        # A history holding only the system prompt is not a conversation: it is
        # the state every process reaches right after __init__ refreshes the
        # prompt, before the first user turn. Persisting it materializes a
        # session dir with a 25KB conversation.json, 0 user turns and
        # turn_count 0 — that is exactly the empty-shell accumulation this
        # guard exists to prevent. Defer the save to the first real turn.
        if not any(m.get("role") != "system" for m in self.history.messages):
            return
        # Keep the resume-list preview in sync with the actual conversation.
        # If no explicit summary is provided, regenerate one from the current
        # input history on EVERY save — otherwise a summary written by an old
        # crash/exception save stays frozen on disk forever (session.py
        # preserves any existing session_summary), so the resume list shows
        # stale turns while turn_count keeps advancing.
        if session_summary is None and self._session_input_history:
            session_summary = self._generate_session_summary()
        save_conversation(
            self._session_dir, self._session_id,
            self.history.messages,
            loaded_skills=list(self._loaded_skills),
            completed=completed,
            session_summary=session_summary,
            session_input_tokens=self._session_input_tokens,
            session_output_tokens=self._session_output_tokens,
            turn_count=self.turn_count,
            session_input_history=self._session_input_history,
        )
        # Save full (pre-eviction) conversation alongside
        self._save_conversation_full()
        # ...and the session's REASONING at the same instant: the thinking log
        # must persist whenever the conversation does, not only when a
        # post-edit inject happens to fire.
        #
        # WHY a second trigger is needed at all: the post-edit dump fires on a
        # WRITE, but a long stretch of decisive reasoning often ends in a READ,
        # a test run, or a turn boundary — no edit, no dump. Those are exactly
        # the stretches whose reasoning a later "point at the turn where you
        # decided X" question needs, and they were the ones with no file on
        # disk. Tying the dump to the conversation save closes that gap: any
        # moment the transcript is durable, the reasoning behind it is too.
        #
        # Same writer as the post-edit path (write_thinking_dump), same file,
        # same format — thinking_search parses ONE shape, not two. Cost is a
        # single join+write of text already in memory, and _save_conversation
        # already runs off the critical path at turn boundaries and periodic
        # checkpoints.
        # Looked up rather than called directly: a partial/duck-typed agent
        # (test stubs, degraded hosts) may carry this save path without the
        # reasoning hook, and this method's contract is that persisting the
        # reasoning NEVER decides whether the transcript lands.
        _save_reasoning = getattr(self, "_save_thinking_log", None)
        if _save_reasoning is not None:
            _save_reasoning()

    def _save_thinking_log(self) -> None:
        """Mirror the session's reasoning next to conversation.json.

        Reads the FULL pre-eviction log (history._full_log) — not the live
        `messages`, which eviction rewrites — so the file keeps the reasoning
        that compaction dropped. Best-effort by contract: a failure here must
        never disturb a conversation save.
        """
        try:
            from flagscale_agent.react.guard.post_edit_far_end import (
                _iter_history_thinking,
                write_thinking_dump,
            )
            entries = _iter_history_thinking(self.history._full_log)
            if not entries:
                return
            write_thinking_dump(
                self._session_dir, entries,
                "Written whenever the conversation is saved (same instant as "
                "conversation.json / conversation_full.json), and immediately "
                "before any post-edit far-end reminder.",
            )
        except Exception:
            pass

    def _save_conversation_full(self):
        """Save the full pre-eviction conversation to conversation_full.json.

        Uses _full_log from HistoryManager which captures all messages
        at append-time before any eviction modifies them.
        """
        import tempfile
        full_log = self.history._full_log
        if not full_log:
            return
        path = os.path.join(self._session_dir, "conversation_full.json")
        data = {
            "session_id": self._session_id,
            "messages": full_log,
            "index_offset": self.history._index_offset,
            "reset_count": self.history._reset_count,
            "turn_count": self.turn_count,
            "session_input_history": self._session_input_history,
        }
        # Atomic write
        try:
            fd, tmp = tempfile.mkstemp(
                dir=self._session_dir, prefix=".tmp_conv_full_", suffix=".json"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _auto_save(self):
        """Auto-save conversation after each completed turn.

        Silent - no user-facing output. Failures are swallowed to avoid
        disrupting the interactive flow.
        """
        try:
            self._save_conversation(completed=False)
        except Exception:
            pass

    #: Minimum gap between two periodic (intra-turn) checkpoints. A timeout
    #: kill gives a ~1s SIGTERM->SIGKILL grace window, so the checkpoint has to
    #: already be on disk BEFORE the kill arrives; saving only at turn
    #: boundaries means a kill landing mid-turn loses the entire run.
    _PERIODIC_SAVE_INTERVAL_SEC = 300.0

    def _maybe_periodic_save(self):
        """Checkpoint the conversation if _PERIODIC_SAVE_INTERVAL_SEC elapsed.

        Called from the tool-result callback (the only per-action hook the
        kernel offers), so the interval is measured between tool calls rather
        than on a wall timer: a run that sits in one very long LLM call still
        gets its checkpoint from the previous tool boundary, and no extra
        thread or timer is needed.

        The write is OFF-THREAD: this method must never make the react loop
        wait on I/O. Order is deliberate --
          1. snapshot the message list here, on the main thread, because
             HistoryManager mutates messages in place (eviction rewrites
             entries); passing the live list to a writer thread would race.
          2. serialise + atomic-replace inside a daemon thread.
        If a previous save is still running, skip this one: the next tool call
        is a better time to save than queueing an unbounded backlog.
        """
        try:
            interval = float(getattr(self, "_PERIODIC_SAVE_INTERVAL_SEC", 0) or 0)
            if interval <= 0:
                return
            now = time.time()
            last = getattr(self, "_last_periodic_save_at", 0.0)
            if last and (now - last) < interval:
                return
            prev = getattr(self, "_periodic_save_thread", None)
            if prev is not None and prev.is_alive():
                return
            import copy
            messages = self.history.messages
            if not messages:
                return
            if not any(m.get("role") != "system" for m in messages):
                return
            # Copy deeply enough that the writer owns its bytes: a shallow
            # list() still shares the inner dicts the loop keeps mutating.
            payload = copy.deepcopy(messages)
            # Reasoning for the SAME checkpoint, snapshotted here on the main
            # thread (strings are immutable, so the entries need no deepcopy).
            # Without this the periodic checkpoint would write a transcript
            # whose reasoning is absent — the differential that matters on a
            # timeout kill, where the periodic save is the ONLY save that ran.
            try:
                from flagscale_agent.react.guard.post_edit_far_end import (
                    _iter_history_thinking as _ith,
                )
                payload_thinking = _ith(self.history._full_log)
            except Exception:
                payload_thinking = []
            self._last_periodic_save_at = now
            self._periodic_save_payload = dict(
                messages=payload,
                thinking_entries=payload_thinking,
                loaded_skills=list(self._loaded_skills),
                session_input_tokens=self._session_input_tokens,
                session_output_tokens=self._session_output_tokens,
                turn_count=self.turn_count,
                session_input_history=list(self._session_input_history),
            )
            t = threading.Thread(
                target=self._periodic_save_worker,
                args=(self._periodic_save_payload,),
                name="periodic-conversation-save",
                daemon=True,
            )
            self._periodic_save_thread = t
            t.start()
        except Exception:
            # A checkpoint is best-effort: it must never disturb the turn.
            pass

    def _periodic_save_worker(self, payload: dict) -> None:
        """Serialise and atomically replace conversation.json (off-thread)."""
        try:
            import tempfile
            session_dir = self._session_dir
            data = {
                "session_id": self._session_id,
                "timestamp": time.time(),
                "completed": False,
                "messages": payload["messages"],
                "loaded_skills": payload["loaded_skills"],
                "metadata": {},
                "session_input_tokens": payload["session_input_tokens"],
                "session_output_tokens": payload["session_output_tokens"],
                "turn_count": payload["turn_count"],
                "session_input_history": payload["session_input_history"],
                "periodic_checkpoint": True,
            }
            path = os.path.join(session_dir, "conversation.json")
            # Preserve an existing summary the same way save_conversation does,
            # so a checkpoint never erases it.
            try:
                if os.path.isfile(path):
                    with open(path, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                    if existing.get("session_summary"):
                        data["session_summary"] = existing["session_summary"]
            except Exception:
                pass
            fd, tmp = tempfile.mkstemp(
                dir=session_dir, prefix=".tmp_conversation_", suffix=".json"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                os.replace(tmp, path)
                # Reasoning alongside the transcript, at the SAME instant (user
                # directive: the thinking log persists whenever the conversation
                # does). Same writer as every other trigger, so thinking_search
                # keeps parsing ONE shape. Best-effort: a failure here must not
                # lose the transcript that just landed.
                try:
                    from flagscale_agent.react.guard.post_edit_far_end import (
                        write_thinking_dump,
                    )
                    write_thinking_dump(
                        session_dir, payload.get("thinking_entries") or [],
                        "Written by a periodic intra-turn checkpoint (same "
                        "instant as conversation.json), and immediately before "
                        "any post-edit far-end reminder.",
                    )
                except Exception:
                    pass
                # Append-only receipt, deliberately SEPARATE from
                # conversation.json: any later turn-boundary save or the
                # SIGTERM handler calls _save_conversation(), which rewrites
                # conversation.json through session.save_conversation() and
                # does NOT carry "periodic_checkpoint" -- so in that file the
                # evidence of a checkpoint is destroyed by the very save that
                # makes the file readable. Without it, every conversation.json
                # ends with mtime == the final save and no flag, which is
                # INDISTINGUISHABLE from "the checkpoint never ran". This
                # one-line receipt survives the overwrite, so one
                # `wc -l periodic_saves.log` answers the question directly.
                try:
                    with open(
                        os.path.join(session_dir, "periodic_saves.log"),
                        "a", encoding="utf-8",
                    ) as _receipt:
                        _receipt.write(
                            f"{time.time():.3f}\t{len(payload['messages'])}\n"
                        )
                except Exception:
                    pass
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except Exception:
            # Off-thread failures are invisible to the turn by design; nothing
            # to report and nothing that should crash.
            pass

    def _generate_session_summary(self) -> str:
        """Generate session summary by showing first 2 and last 2 user inputs.
        
        Uses _session_input_history (pure user inputs, no system injections).
        
        Format:
        [1] <first input, truncated to 80 chars>
        [2] <second input, truncated to 80 chars>
        ...
        [N-1] <second-to-last input, truncated to 80 chars>
        [N] <last input, truncated to 80 chars>
        """
        try:
            user_inputs = self._session_input_history
            if not user_inputs:
                return "(no user input)"
            
            def truncate_text(text: str, max_len=80):
                if len(text) > max_len:
                    return text[:max_len] + "..."
                return text
            
            lines = []
            total = len(user_inputs)
            
            if total <= 4:
                for i, text in enumerate(user_inputs, 1):
                    lines.append(f"[{i}] {truncate_text(text)}")
            else:
                for i in range(2):
                    lines.append(f"[{i+1}] {truncate_text(user_inputs[i])}")
                lines.append("...")
                for i in range(total-2, total):
                    lines.append(f"[{i+1}] {truncate_text(user_inputs[i])}")
            
            return "\n".join(lines)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"[Session Summary] Failed: {e}")
            return "(summary generation failed)"

    def _generate_hard_reset_summary(self) -> str:
        """Call LLM to generate a work-state summary for hard reset continuation.

        Uses all current messages as context. The summary should capture:
        - What task is being worked on
        - Key progress and decisions made
        - Current step / what to do next
        - Critical paths, values, configs discovered

        Returns empty string on failure (fallback to programmatic summary).
        """
        from flagscale_agent.react import display
        
        try:
            # Use get_messages() — the VALIDATED view, not the raw list.
            #
            # This summary is generated from inside the hard_reset tool's own
            # execute(), so the LAST message in history is the assistant turn
            # carrying tool_use(hard_reset): its tool_result is appended only
            # after the tool returns, i.e. after this function has run. Sending
            # the raw list therefore puts an unanswered tool_use immediately
            # before the summary prompt, and the gateway rejects the whole
            # request with "`tool_use` ids were found without `tool_result`
            # blocks immediately after: call_...". The summary then degraded to
            # the programmatic fallback, losing the work state compaction
            # exists to preserve (observed on session 48a54d7b, reset #7).
            #
            # get_messages() runs _validate_tool_pairs, whose
            # _synthesize_missing_tool_results inserts a synthesized result for
            # exactly this forward-orphan direction (and prunes the reverse one).
            # Strip internal fields (like _ext_idx) that APIs do not accept
            messages = []
            for msg in self.history.get_messages():
                clean = {k: v for k, v in msg.items() if not k.startswith("_")}
                messages.append(clean)

            # Also include plan status if available
            plan_info = ""
            try:
                from flagscale_agent.react.tools.plan import PlanManager
                pm = PlanManager()
                status = pm.get_status()
                if status:
                    plan_info = f"\nCurrent plan:\n{status}"
            except Exception:
                pass  # Plan fetch failure is non-critical

            prompt_msgs = [
                {"role": "user", "content": (
                    "You are generating a context continuation summary. The conversation "
                    "is being compacted to free up context space. Summarize the FULL work "
                    "state in a structured format that will allow seamless continuation.\n\n"
                    "Include:\n"
                    "1. TASK: What is being worked on (one paragraph). State the task's "
                    "hard constraints VERBATIM (exact version, tool, format, method the task "
                    "named) — these are the task's identity and must survive compaction intact.\n"
                    "2. PROGRESS: Key steps completed, decisions made, paths/values discovered\n"
                    "3. CURRENT STATE: What was just happening, any pending operations\n"
                    "4. NEXT STEPS: What to do next\n"
                    "5. CRITICAL CONTEXT: File paths, configs, error messages, any values "
                    "that would be lost without this summary\n"
                    "6. CONSTRAINTS & RULED-OUT APPROACHES: Every approach ALREADY TRIED AND "
                    "REJECTED and WHY (e.g. 'downgrading to v3.7 is NOT acceptable — task "
                    "requires v2.2', 'config X deadlocks', 'path Y is a dead end'). This is the "
                    "MOST easily lost and MOST damaging to lose: after compaction you will "
                    "re-infer the task from leftover files and risk reverting to a degraded "
                    "approach you already proved wrong. Preserve these negative constraints "
                    "explicitly — a ruled-out approach stays ruled out after compaction.\n\n"
                    f"{plan_info}\n\n"
                    "Be comprehensive but concise. This summary replaces the full conversation "
                    "history. Output the summary directly, no preamble."
                )}
            ]

            # Prepend the current conversation as context
            context_msgs = list(messages) + prompt_msgs
            
            # Call LLM with error handling
            # chat_stream returns Iterator[Dict] yielding events directly
            stream = self.provider.chat_stream(context_msgs, [])
            if stream is None:
                display.warn("[Hard Reset Summary] chat_stream returned None")
                return ""
            
            result_text = ""
            for event in stream:
                if isinstance(event, dict):
                    if event.get("type") == "text":
                        result_text += event.get("content", "")
            
            result_text = result_text.strip()
            if not result_text:
                display.warn("[Hard Reset Summary] LLM returned empty result")
            return result_text
            
        except TypeError as e:
            display.warn(f"[Hard Reset Summary] Type error: {e}")
            return ""
        except Exception as e:
            display.warn(f"[Hard Reset Summary] Unexpected error: {type(e).__name__}: {e}")
            return ""

    def _build_programmatic_summary(self) -> str:
        """Build a programmatic fallback summary when LLM call fails."""
        parts = ["[Context Hard Reset - conversation auto-compacted]"]

        # Plan status
        try:
            from flagscale_agent.react.tools.plan import PlanManager
            pm = PlanManager()
            status = pm.get_status()
            if status:
                parts.append(f"\n## Current Plan\n{status}")
        except Exception:
            pass

        # Session metadata
        parts.append(f"\nSession dir: {self._session_dir}")
        parts.append(f"Reset count: {self.history._reset_count}")
        parts.append(f"Full conversation log: {self._session_dir}/conversation_full.json")
        parts.append("\nUse read_file on conversation_full.json or memory_list() for more context.")
        parts.append(
            "\n[!] CONSTRAINTS WARNING: This compaction may have dropped the task's hard "
            "constraints and the approaches you already ruled out. Before acting, recover them "
            "from plan notes and memory (memory_read/memory_list) — do NOT re-infer the task "
            "from leftover files in the workdir and revert to a degraded approach you already "
            "rejected. A ruled-out approach stays ruled out."
        )

        return "\n".join(parts)

    # ── Mechanical state injection for hard reset ─────────────────────────────
    # A hard reset otherwise relies on the MODEL's own summary prose, which is
    # unverified and can silently drop the task's identity. These helpers
    # re-inject the load-bearing state VERBATIM (not a model paraphrase) so the
    # fresh window cannot lose: (1) the original task text, (1b) the most
    # recent real user turn (the CURRENT working directive - a session spans
    # many turns and each turn's instruction governs its own stretch of work),
    # (2) the active plan, (3) the memory keys touched this session. Each
    # degrades INDEPENDENTLY — one failing never aborts the reset. Sizes are
    # capped so the block cannot defeat the point of the reset.
    _MECH_TASK_CAP = 4000
    _MECH_PLAN_CAP = 3000
    _MECH_MEMORY_MAX_KEYS = 40
    _MECH_LAST_TURN_CAP = 2000
    _MECH_LAST_TURN_DEPTH = 5

    # Intra-stream degenerate-repeat detection (see _call_llm_stream). A single
    # response can emit an unbounded cycle of filler lines inside its THINKING
    # channel, which the kernel's per-response window cannot see. Calibrated on
    # a degenerate region: it shows 6 distinct lines in a 16-line window
    # (longest 18 chars) while genuine reasoning shows 16 distinct in the same
    # window (longest 583 chars). The bound is 8, not 6, so that a balanced
    # 8-phrase cycle (the same dead loop with more filler variety) is caught too
    # without reaching genuine reasoning's 16. 0 disables.
    INTRA_STREAM_REPEAT_WINDOW = 16
    INTRA_STREAM_REPEAT_DISTINCT_MOST = 8

    # In-stream wall-clock cap for a PURE-thinking stream. At the served decode
    # rate of the GLM Anthropic-compat endpoint (~4.6 tok/s): a 16384-token token
    # cap corresponds to ~2200-3500s of wall clock, so no TOKEN-based cap can
    # ever fire inside a 900s budget — a single slow stream would eat the whole
    # turn and end it with only a placeholder. The cap is
    # TIME, not tokens: abort the stream once it has been pure thinking for
    # this many seconds and no visible output has appeared. 0 disables.
    IN_STREAM_THINKING_WALL_SEC = 240

    # Hard ceiling for the force_tool watchdog exemption (see the _wd_limit
    # derivation in _call_llm_stream). This used to be an implicit 2× of
    # IN_STREAM_THINKING_WALL_SEC, which meant raising the normal wall silently
    # raised the exemption too (240→360 would push it 480→720s, leaving only
    # 180s of a 900s agent budget). Pinned to its own constant so the two can be
    # tuned independently.
    FORCE_TOOL_WALL_CEIL_SEC = 480

    # Char-collapse floor (see _detect_char_collapse in this module): a
    # degenerate stream can emit ONE line of ~119k consecutive '0' bytes
    # (122K zeros in a 145KB log) — filler WITHOUT newlines, which the line-window
    # above never evaluates (its `while "\n" in _intra_buf` gate stays closed).
    # The tail buffer is scanned after every thinking delta; a monotone run of
    # one byte this long cannot be genuine reasoning (a proof sketch names its
    # terms; a payload names its delimiter). 0 disables.
    INTRA_STREAM_CHAR_COLLAPSE_MIN_RUN = 1024

    # Single-line phrase-cycle detection (fifth filler mode): a newline-free
    # cycle of short filler phrases. The line-window above only evaluates
    # completed lines, so a cycle with no newline is invisible to it. A
    # calibration probe over healthy whole logs (incl. tool echo — a SUPERSET
    # of the thinking-only stream this scans) bottoms out at 65 distinct chars
    # in any 4096-char
    # window; an English filler cycle repeats a tiny phrase set (a 4-6 phrase
    # loop holds ~19-30 distinct bytes). The bound 32 keeps 2x margin under
    # the healthy floor and catches any realistic phrase cycle. 0 disables.
    INTRA_STREAM_CYCLE_TAIL_CHARS = 4096
    INTRA_STREAM_CYCLE_DISTINCT_MAX = 32

    # _declared_delivery_paths() retired along with the first-artifact guard and
    # the plan oracle fields (its only caller was deleted).

    def _mech_original_task(self) -> str:
        """First user turn of the session = the original task text, verbatim.

        Known limit (inherent): a real FIRST task that quotes the exact
        harness continuation header shape is indistinguishable from a prior
        continuation and will be skipped here.
        """
        try:
            for msg in self.history._full_log:
                if msg.get("role") != "user":
                    continue
                content = msg.get("content", "")
                if content is None:
                    continue
                if isinstance(content, list):
                    parts = []
                    for b in content:
                        if isinstance(b, dict):
                            parts.append(str(b.get("text", "") or b.get("content", "")))
                        else:
                            parts.append(str(b))
                    text = "".join(parts)
                else:
                    text = str(content)
                text = text.strip()
                if not text:
                    continue
                # Skip ONLY a harness-injected continuation — identified by the
                # exact header _build_continuation_message emits:
                #   "[Context Hard Reset #<n> - conversation auto-compacted]".
                # A real task that merely STARTS with "[Context Hard Reset" (e.g. it
                # quotes an earlier reset paste) must NOT be dropped, and a task that
                # itself begins with the marker must still be returned.
                if (text.startswith("[Context Hard Reset #")
                        and " - conversation auto-compacted]" in text[:120]):
                    continue
                if len(text) > self._MECH_TASK_CAP:
                    text = text[: self._MECH_TASK_CAP] + "\n...[truncated]"
                return text
            return "(unavailable: no user turn found in full log)"
        except Exception as e:
            return f"(unavailable: {type(e).__name__})"

    def _mech_last_user_turn(self) -> str:
        """Last (up to 5) REAL user turns = the CURRENT directive chain, verbatim.

        A session spans many turns and each turn's instruction governs its own
        stretch of work; the current working directive is often a SHORT CHAIN
        of recent turns ("run the tests" -> "not right, check the log" ->
        "commit the fix"), so only the last turn is not enough. Returns up to
        _MECH_LAST_TURN_DEPTH=5 turns as an oldest->newest timeline with [-N]
        markers; [-1] is the CURRENT directive. A single turn renders as plain
        text (no [-1] marker) for backward compatibility.

        Primary source: _session_input_history — only genuine user inputs enter
        it (slash commands are filtered before append; guard/tool-result/
        continuation messages never enter). Fallback (single-shot/worker paths
        where that list is empty): backward scan of _full_log skipping
        tool-result user messages and harness continuation headers. Known
        limits, both inherent and disclosed: (a) guard block/escalate
        injections are bare unmarked user messages and cannot be excluded
        here; (b) a real user task that QUOTES the exact harness continuation
        header shape is indistinguishable from a genuine prior continuation
        and will be skipped in this fallback (the primary source does not
        have this problem — only genuine inputs enter it).
        """
        try:
            texts = []  # type: list
            inputs = getattr(self, "_session_input_history", None)
            if inputs:
                for raw in inputs[-self._MECH_LAST_TURN_DEPTH:]:
                    text = str(raw).strip()
                    if text:
                        texts.append(text)
            else:
                from flagscale_agent.react.history import _is_tool_result
                for msg in reversed(self.history._full_log):
                    if msg.get("role") != "user":
                        continue
                    content = msg.get("content", "")
                    if content is None:
                        continue
                    if _is_tool_result(msg):
                        continue
                    if isinstance(content, list):
                        parts = []
                        for b in content:
                            if isinstance(b, dict):
                                parts.append(str(b.get("text", "") or b.get("content", "")))
                            else:
                                parts.append(str(b))
                        text = "".join(parts)
                    else:
                        text = str(content)
                    text = text.strip()
                    if not text:
                        continue
                    if (text.startswith("[Context Hard Reset #")
                            and " - conversation auto-compacted]" in text[:120]):
                        continue
                    texts.append(text)
                    if len(texts) >= self._MECH_LAST_TURN_DEPTH:
                        break
                # fallback scanned newest->oldest; normalize to oldest->newest
                # so both sources share one timeline order.
                texts.reverse()
            if not texts:
                return "(unavailable: no real user turn found in full log)"
            for i, t in enumerate(texts):
                if len(t) > self._MECH_LAST_TURN_CAP:
                    texts[i] = t[: self._MECH_LAST_TURN_CAP] + "\n...[truncated]"
            if len(texts) == 1:
                return texts[0]
            numbered = []
            n_total = len(texts)
            for idx, t in enumerate(texts):
                n = idx - n_total  # -n_total, ... -2, -1
                marker = "[-1] (CURRENT directive)" if n == -1 else f"[{n}]"
                numbered.append(f"{marker} {t}")
            return "\n".join(numbered)
        except Exception as e:
            return f"(unavailable: {type(e).__name__})"

    def _mech_active_plan(self) -> str:
        """The active plan rendered verbatim (statuses + acceptance + notes)."""
        try:
            plan = self.task_plan.get_active()
            if not plan:
                return "(no active plan)"
            text = self.task_plan._format_plan(plan)
            if len(text) > self._MECH_PLAN_CAP:
                text = text[: self._MECH_PLAN_CAP] + "\n...[truncated]"
            return text
        except Exception as e:
            return f"(unavailable: {type(e).__name__})"

    def _mech_memory_keys(self) -> str:
        """Keys of memory entries written or updated in THIS session.

        Keys only (not content) — the content survives the reset on disk; the
        agent re-reads what it needs with memory_read(key=...).
        """
        try:
            entries = self.memory.list_entries()
            sid = getattr(self, "_session_id", "")
            keys = sorted({
                e.get("key", "")
                for e in entries
                if e.get("key") and sid and (
                    e.get("created_session") == sid
                    or e.get("updated_session") == sid
                )
            })
            if not keys:
                return "(no memory keys written this session)"
            shown = keys[: self._MECH_MEMORY_MAX_KEYS]
            lines = [f"- {k}" for k in shown]
            if len(keys) > len(shown):
                lines.append(f"- ...and {len(keys) - len(shown)} more (memory_list())")
            return "\n".join(lines)
        except Exception as e:
            return f"(unavailable: {type(e).__name__})"

    def _build_mechanical_state_block(self) -> str:
        """Assemble the verbatim mechanical-state block for the continuation.

        Returns "" on total failure — the reset must proceed regardless.
        """
        try:
            return (
                "## MECHANICAL STATE - harness-injected, VERBATIM (not a model summary)\n"
                "Re-injected by the harness on every hard reset and authoritative: the\n"
                "model summary below is SUPPLEMENTARY and may be stale or lossy. Re-read\n"
                "these before acting.\n\n"
                "### (1) ORIGINAL TASK - first user turn, verbatim\n"
                f"{self._mech_original_task()}\n\n"
                "### (1b) LAST 5 USER TURNS - current directive chain, oldest->newest\n"
                "    ([-1] = CURRENT directive; older ones may be superseded by it)\n"
                f"{self._mech_last_user_turn()}\n\n"
                "### (2) ACTIVE PLAN - verbatim\n"
                f"{self._mech_active_plan()}\n\n"
                "### (3) MEMORY KEYS WRITTEN THIS SESSION - read with memory_read(key=...);\n"
                "    their content survives the reset even though the conversation did not\n"
                f"{self._mech_memory_keys()}"
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"[Hard Reset] mechanical state block failed: {e}")
            return ""

    def _build_continuation_message(self, summary: str) -> str:
        """Build the full continuation message to inject after hard reset."""
        # This builder runs BEFORE history.hard_reset() increments _reset_count,
        # so the reset being built is (#current + 1). Label it with the actual
        # reset number so the header agrees with the persisted reset_count.
        reset_count = self.history._reset_count + 1
        total_messages = len(self.history._full_log)

        header = (
            f"[Context Hard Reset #{reset_count} - conversation auto-compacted]\n"
            f"Previous conversation: {total_messages} messages total, "
            f"saved in conversation_full.json.\n"
            f"Session: {self._session_dir}\n"
        )

        footer = (
            "\n---\n"
            "If you need more historical context, use:\n"
            "- plan_status() for current task state\n"
            "- memory_list() for cross-session knowledge\n"
            "- read_file on conversation_full.json for full history\n"
            "- recall(index=N) for specific messages by index"
        )

        # Mechanical verbatim block comes FIRST (authoritative); the model
        # summary is supplementary. Empty block degrades to the old format.
        mech = self._build_mechanical_state_block()
        mech_part = f"{mech}\n\n" if mech else ""
        return f"{header}\n{mech_part}{summary}\n{footer}"

    def _hard_reset_context(self):
        """Execute hard reset: generate summary, clear context, rebuild.

        This is called when should_hard_reset() is True. Uses the 40%
        remaining headroom to call LLM for summary before clearing.
        """
        from flagscale_agent.react import display

        display.warn("[Hard Reset] Context pressure high, compacting conversation...")

        # 1. Generate LLM summary (we have headroom since working_window < max)
        summary = self._generate_hard_reset_summary()
        if not summary:
            display.warn("[Hard Reset] LLM summary failed, using programmatic fallback.")
            summary = self._build_programmatic_summary()

        # 2. Build continuation message
        continuation = self._build_continuation_message(summary)

        # 3. Execute hard reset on history manager
        stats = self.history.hard_reset(continuation, preserve_last_n=4)

        # 4. Save conversation state (persist full_log)
        self._save_conversation_full()
        
        # 5. Notify guards that recovery happened
        if hasattr(self, 'kernel') and self.kernel and self.kernel.deps.guard_registry:
            for guard in self.kernel.deps.guard_registry.guards:
                if hasattr(guard, 'notify_recovery'):
                    guard.notify_recovery()

        display.warn(
            f"[Hard Reset] Done. Cleared {stats['cleared_count']} messages, "
            f"kept last {stats['preserved_count']}. Reset #{stats['reset_count']}."
        )

    def _exit(self):
        display.goodbye()
        # Generate session summary before saving
        summary = self._generate_session_summary()
        self._save_conversation(completed=False, session_summary=summary)
        # Reap any still-running background shell jobs before exiting.
        try:
            from flagscale_agent.react.tools.shell import _JOB_REGISTRY
            _JOB_REGISTRY.cleanup_all()
        except Exception:
            pass
        sys.exit(0)

    # ── Main entry ──────────────────────────────────────────────────────────

    def run(self, single_shot_query: str | None = None):
        if single_shot_query:
            self._run_single_shot(single_shot_query)
            return

        # Check for --auto-resume from /reload command
        auto_resume_id = None
        for arg in sys.argv:
            if arg.startswith("--auto-resume="):
                auto_resume_id = arg.split("=", 1)[1]
                break

        extra = self._startup_hints()
        display.banner(self.config.provider, self.config.model,
                       context_window=self.config.max_context_tokens, extra_lines=extra)
        self._check_proxy()

        if auto_resume_id:
            # Auto-resume after /reload - find and restore the session
            self._auto_resume(auto_resume_id)
        else:
            self._check_resume()

        from flagscale_agent.react.paths import get_input_history_file
        history_file = get_input_history_file()
        os.makedirs(os.path.dirname(history_file), exist_ok=True)
        # ── watchdog trace sink ──────────────────────────────────────────
        # The on-screen warning path (``display.warn``) renders *through*
        # prompt_toolkit, which is the very machinery that breaks when the
        # prompt wedges — so an alert painted there can be invisible exactly
        # when it is needed. On 2026-12-08 a dead prompt went five hours with
        # no record of whether the watchdog even ran; this file fixes that by
        # appending outside every rendering path.
        watchdog_log = os.path.join(os.path.dirname(history_file), "watchdog.log")

        def _watchdog_trace(msg: str) -> None:
            """Append one watchdog event to a durable, render-free log."""
            try:
                if os.path.getsize(watchdog_log) > 4 * 1024 * 1024:
                    os.replace(watchdog_log, watchdog_log + ".1")
            except Exception:
                pass
            try:
                with open(watchdog_log, "a", encoding="utf-8") as fh:
                    fh.write(
                        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                        f"pid={os.getpid()} {msg}\n"
                    )
            except Exception:
                pass
        completer = WordCompleter(
            ["/quit", "/reload", "/resume", "/session"],
            sentence=True,
        )
        # Key bindings: Enter submits, but pasted newlines are preserved
        kb = KeyBindings()
        submit_state = {"started": None}

        @kb.add("enter", filter=~vi_insert_mode & ~emacs_insert_mode)
        @kb.add("enter", filter=vi_insert_mode | emacs_insert_mode)
        def _submit(event):
            """Enter always submits (even in multiline mode)."""
            # Stamp the accept window. If ``validate_and_handle`` never returns
            # — e.g. the history append blocks on a wedged network filesystem —
            # no input signal can see it: the key was read *and* dispatched, so
            # the kernel buffer and prompt_toolkit's queues are both empty.
            # This stamp is the only evidence of that state.
            submit_state["started"] = time.monotonic()
            try:
                event.current_buffer.validate_and_handle()
            finally:
                submit_state["started"] = None

        def _build_session():
            return PromptSession(
                history=FileHistory(history_file),
                completer=completer,
                multiline=True,
                key_bindings=kb,
                style=PromptStyle.from_dict({
                    "prompt": "#87d787 bold",
                    "": "#e4e4e4",
                }),
            )

        session = _build_session()

        # ── Interactive input watchdog ──
        # prompt_toolkit can occasionally wedge on its input fd: the process
        # stays alive and the pane keeps rendering, but keystrokes are never
        # consumed (observed as a main thread parked in ep_poll while stdin
        # has pending, unread bytes). guard_state["at_prompt"] is True only
        # while blocked in session.prompt(), so a long model/tool turn can
        # never trip the watchdog. On a confirmed wedge it escalates to
        # SIGINT; watchdog_state["tripped"] then tells the except below to
        # rebuild the prompt session instead of treating it as a user exit.
        from flagscale_agent.react.prompt_watchdog import (
            PromptWatchdog,
            force_raw_mode,
            foreign_tty_readers,
            ldisc,
            reap_tty_readers,
            reset_line_discipline,
            tty_mode,
        )
        guard_state = {"at_prompt": False}
        watchdog_state = {"tripped": False}

        def _on_watchdog_sigint():
            watchdog_state["tripped"] = True

        def _tty_reader_probe() -> bool:
            """Third wedge class: a foreign process is draining our input.

            ``shell`` launches every child with ``stdin=DEVNULL``, so a healthy
            background job never holds the tty. A process still reading our
            terminal (e.g. a leaked ``head -1``) steals keystrokes before
            prompt_toolkit sees them — invisible to both ``select`` and the
            userspace backlog. Report it so the watchdog can reap it.
            """
            return bool(foreign_tty_readers())

        def _on_tty_reader():
            # Remove the cause, not the symptom: a SIGINT to *us* leaves the
            # thief alive and still eating keys. Kill the thief instead.
            reap_tty_readers(logger=display.warn)

        def _submit_probe() -> float:
            """Seconds a submitted line has been stuck inside the accept path."""
            started = submit_state["started"]
            return 0.0 if started is None else time.monotonic() - started

        def _pending_input_backlog() -> bool:
            """Keys read off the tty but not yet dispatched by prompt_toolkit.

            The classic wedge leaves bytes unread in the kernel (caught by
            ``select``). A second wedge class has the reader *consume* the
            keystroke and then stall before dispatching it, so ``select`` on the
            fd sees nothing while the key sits in prompt_toolkit's userspace
            queues. Consult both ``KeyProcessor.input_queue`` (fed but not
            processed) and ``Vt100Input._buffer`` (parsed but not fed).
            """
            app = getattr(session, "app", None)
            if app is None:
                return False
            kp = getattr(app, "key_processor", None)
            if kp is not None and getattr(kp, "input_queue", None):
                return True
            inp = getattr(app, "input", None)
            buf = getattr(inp, "_buffer", None) if inp is not None else None
            return bool(buf)

        def _on_ldisc_reset() -> bool:
            """Fifth wedge class: the *invisible* N_TTY input backlog.

            Measured on 2026-12-10: bytes written to the pty were accepted but
            never marked readable, so ``select``/``epoll`` reported idle forever
            and every check above legitimately saw a healthy prompt. Nothing is
            lost — the bytes sit in the tty — but nothing wakes the reader
            either. Detaching and re-attaching the line discipline discards that
            state in the kernel, which is a repair no signal can perform.

            The ``n_null`` window discards *output*, so one repaint may be lost;
            ask for one afterwards. A keystroke landing inside the same ~50 us
            window is dropped, which is why ``ldisc_idle`` only lets this run on
            a prompt that has been empty for a long time.
            """
            ok = reset_line_discipline(0)
            try:
                os.kill(os.getpid(), signal.SIGWINCH)
            except Exception:
                pass
            return ok

        watchdog = PromptWatchdog(
            is_at_prompt=lambda: guard_state["at_prompt"],
            on_sigint=_on_watchdog_sigint,
            pending_probe=_pending_input_backlog,
            tty_reader_probe=_tty_reader_probe,
            on_tty_reader=_on_tty_reader,
            tty_mode_probe=lambda: tty_mode(0),
            on_cooked_tty=lambda: force_raw_mode(0),
            submit_probe=_submit_probe,
            ldisc_probe=lambda: ldisc(0),
            on_ldisc_reset=_on_ldisc_reset,
            trace=_watchdog_trace,
            logger=display.warn,
        )
        watchdog.start()

        while True:
            guard_state["at_prompt"] = True
            try:
                user_input = session.prompt([("class:prompt", "> ")]).strip()
            except (EOFError, KeyboardInterrupt):
                guard_state["at_prompt"] = False
                if watchdog_state["tripped"]:
                    # A wedged input loop was broken by the watchdog: rebuild a
                    # fresh prompt session and keep going rather than exiting.
                    watchdog_state["tripped"] = False
                    display.warn("input loop was stuck — prompt session rebuilt")
                    try:
                        session = _build_session()
                    except Exception:
                        pass
                    continue
                self._exit()
                break
            except BaseException:
                guard_state["at_prompt"] = False
                raise
            guard_state["at_prompt"] = False

            if not user_input:
                continue

            # Collapse multi-line pasted input display
            if "\n" in user_input:
                display.pasted_input(user_input)

            if self._command_handler.handle_slash_command(user_input):
                continue

            self._inject_context()
            self._session_input_history.append(user_input)
            # _pin: a genuine user turn must never be evicted (see
            # HistoryManager.get_evictable_indexes). Harness-authored
            # user-role messages (nudges, guard blocks) stay evictable.
            self.history.append({"role": "user", "content": user_input, "_pin": True})
            try:
                self._react_loop()
            except KeyboardInterrupt:
                display.interrupted()
                self._interrupted = True
                self._auto_save()
                continue

            # Auto-save after each complete user turn
            self._auto_save()


    def _run_single_shot(self, query: str):
        # Resume mode (multi-agent dialogue channel): the parent is continuing
        # THIS worker WITH A MESSAGE. We re-entered the worker's EXISTING session
        # dir (same id, inherited via env — so this whole object already loaded
        # that history) and the parent's message is the next user turn. The child
        # keeps its history/state and carries on in-context.
        resume_msg = resolve_resume_query()
        if resume_msg is not None:
            if getattr(self, "_plan_guard", None) is not None:
                self._plan_guard.set_single_shot(True)
            if getattr(self, "_startup_guard", None) is not None:
                self._startup_guard.set_single_shot(True)
            self._restore_for_resume()
            self._inject_context()
            self.history.append({"role": "user", "content": resume_msg, "_pin": True})
            try:
                self._react_loop()
            except Exception:
                display.warn("WorkerAgent._run_single_shot() react loop failed")
            finally:
                self._finalize_single_shot()
            return

        # Unsupervised run: the plan (with acceptance/verification) stands in
        # for the absent human supervisor, so PlanGuard enforces it (block
        # after an observation budget) rather than merely reminding.
        if getattr(self, "_plan_guard", None) is not None:
            self._plan_guard.set_single_shot(True)
        # Same rationale: no human to nudge toward setup discipline, so the
        # StartupGuard enables its single-shot phases (NetworkProbePhase requiring
        # a lightweight probe before the first heavy net op, and ResearchPhase
        # requiring one research pass before real work).
        if getattr(self, "_startup_guard", None) is not None:
            self._startup_guard.set_single_shot(True)
        self._inject_context()
        # Worker mode: the CLI positional arg is a contract PATH; resolve
        # to the full contract text + role prefix before the loop sees it.
        query = resolve_worker_query(query)
        # Blind-spot region (slim reader mode). The
        # statement is read `_BLINDSPOT_ROUNDS` times, each pass asking ONLY
        # where the statement leaves an outcome-bearing point undetermined; the
        # union of those lines becomes a RESIDENT REGION of the system prompt
        # (see PromptBuilder), not a user turn. Gated by env so a batch that did
        # not opt in is byte-identical to before: when the feature is off this
        # returns "" and the region never renders.
        #
        # WHY THE SYSTEM PROMPT AND NOT A USER TURN. The old design injected the
        # twelve-viewpoint readings as pinned user turns. On a long graded run
        # those blocks were delivered and NEVER opened — zero of the
        # reading-unique eight-word sequences appeared anywhere in the assistant
        # output. A user turn early in a long
        # run scrolls out of attention; the system prompt is in front of the
        # model on every turn. The slim region is small enough to ride there.
        #
        # The task statement itself is still appended FIRST as the first user
        # turn — unchanged — so _mech_original_task() (and hard-reset's "### (1)
        # ORIGINAL TASK") still reads the task text at turn [0].
        # NON-BLOCKING: this read is a forced-thinking LLM call whose latency is
        # heavy-tailed (minutes, with a long tail on the same prompt). Blocking
        # here loses the region whenever the tail is long — the result then
        # arrives as `timed_out=1 lines=0`. Spawn it
        # in the background and adopt it at the next turn boundary; the region
        # still reaches the system prompt, just not before turn 1.
        self._blindspot_block = self._auto_read_blindspots(query, background=True)
        # Headless user-task runs (not a resumed worker, not a worker contract)
        # get a one-line nudge appended to the user's own task text: the task
        # should be tackled in multi-agent mode, fanning out concurrent workers
        # for efficiency and completion quality. Workers and resumed workers are
        # excluded — their contract/resume text is parent-authored and must not
        # be rewritten.
        # [DISABLED]
        # query = _run_single_shot_append_nudge(
        #     query, worker=is_worker(), resume=resolve_resume_query() is not None)
        # The task statement is the first user turn (see note above).
        self.history.append({"role": "user", "content": query, "_pin": True})
        # Rebuild the system prompt NOW so the blind-spot region is present from
        # the model's very first turn (the region is read from
        # self._blindspot_block by PromptBuilder on every refresh).
        if self._blindspot_block:
            try:
                self._refresh_system_prompt(
                    plan_context=self._build_plan_context(), bump_turn=False)
            except Exception:
                pass  # a region-render hiccup must never break the run
        try:
            self._react_loop()
        except Exception:
            display.warn("WorkerAgent._run_single_shot() react loop failed")
        finally:
            self._finalize_single_shot()

    def _finalize_single_shot(self):
        # Headless single-shot has no per-turn REPL save (unlike the
        # interactive loop), so persist explicitly here to guarantee a
        # normally-completed run is durable. A harness timeout that kills
        # the process mid-run is handled separately by the SIGTERM handler
        # installed in _install_signal_handlers().
        self._auto_save()
        # Worker that exits without calling report_result would leave the
        # ledger stuck in RUNNING; close it now.
        try:
            finalize_worker_if_no_report()
        except Exception:
            pass
        try:
            from flagscale_agent.react.tools.shell import _JOB_REGISTRY
            _JOB_REGISTRY.cleanup_all()
        except Exception:
            pass

    def _restore_for_resume(self):
        """Re-enter THIS worker's existing nested session in-context.

        Called at the top of a resumed single-shot run. The session id/dir came
        in via env (FLAGSCALE_SESSION_ROOT/ID), so __init__ already bound and
        locked the existing dir; here we load the persisted conversation into
        history so the resumed turn continues the SAME context, not a fresh one.
        """
        conv_path = os.path.join(self._session_dir, "conversation.json")
        if not os.path.isfile(conv_path):
            return  # nothing to restore — first touch of this dir
        try:
            with open(conv_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            display.warn(f"[resume] could not load prior session: {e}")
            return
        # Reuse the same loader the interactive /reload path uses, minus the
        # directory rebinding (we are already bound to the right dir).
        self._load_session_data(data)
        # The resumed run's node is already bound; keep the inherited id.
        self._session_id = data.get("session_id", self._session_id)

    def _load_session_data(self, data: dict):
        """Load persisted conversation messages + counters into this agent.

        Extracted from _restore_session so both interactive resume/reload and
        the worker's resume path share one loader. The caller is responsible for
        having bound self._session_dir correctly before calling.
        """
        # Restore _full_log from conversation_full.json if it exists (preserves
        # the complete audit trail across /reload and hard resets).
        session_dir = self._session_dir
        full_log_path = os.path.join(session_dir, "conversation_full.json")
        full_log_seeded = False
        if os.path.isfile(full_log_path):
            try:
                with open(full_log_path, "r", encoding="utf-8") as f:
                    full_data_on_disk = json.load(f)
                full_msgs = full_data_on_disk.get("messages", [])
                if full_msgs:
                    import copy
                    self.history._full_log = [copy.deepcopy(m) for m in full_msgs]
                    self.history._index_offset = full_data_on_disk.get("index_offset", 0)
                    self.history._reset_count = full_data_on_disk.get("reset_count", 0)
                    full_log_seeded = True
            except Exception:
                pass

        messages = data.get("messages", [])
        # Skip the old system prompt - we already have a fresh one from __init__
        for msg in messages:
            if msg.get("role") == "system":
                continue
            if full_log_seeded:
                self.history._messages.append(msg)
                msg["_ext_idx"] = msg.get("_ext_idx", len(self.history._full_log))
            else:
                self.history.append(msg)
        self._session_input_history = data.get("session_input_history", [])
        self.turn_count = data.get("turn_count", len(self._session_input_history))
        loaded = data.get("loaded_skills", [])
        self._session_input_tokens = data.get("session_input_tokens", 0)
        self._session_output_tokens = data.get("session_output_tokens", 0)
        for skill_name in loaded:
            try:
                content = self.skill_manager.load(skill_name)
                if content:
                    self._loaded_skills.add(skill_name)
            except Exception:
                pass
        self._refresh_system_prompt()

    def _restore_session(self, data: dict, session_dir: str):
        """Restore a previous session - take over its session_id and dir."""
        # Concurrency guard: refuse to bind a directory another live agent
        # process holds. This must happen BEFORE any state is re-pointed.
        holder = get_session_lock_holder(session_dir)
        if holder:
            print(display.red(
                f"[resume] REFUSED: session directory is held by another live agent "
                f"process (PID {holder.get('pid')}, started {holder.get('start', '?')}: "
                f"{holder.get('cmd', '?')}). Two processes writing the same session "
                f"would corrupt each other's history. Resume a different session or "
                f"stop the holder first."
            ))
            raise SessionLockedError(session_dir, holder)

        # Rebinding: release the old directory's lock only after the new one
        # is secured. Same-dir rebind (already-bound directory re-restored)
        # and cross-dir rebind both end holding exactly one lock.
        old_session_dir = self._session_dir
        old_lock_fd = getattr(self, "_session_lock_fd", None)
        new_lock_fd = acquire_session_lock(session_dir)  # raises SessionLockedError if taken meanwhile
        self._session_id = data.get("session_id", self._session_id)
        self._session_dir = session_dir
        if new_lock_fd is not old_lock_fd:
            if old_lock_fd is not None:
                release_session_lock(old_lock_fd)
            self._session_lock_fd = new_lock_fd

        # Re-point plan to old session's dirs
        self.task_plan._dir = os.path.join(session_dir, "plans")
        # Re-point swap store to restored session's dir
        from flagscale_agent.react.swap_store import SwapStore
        from flagscale_agent.react.context_manager import ContextManager
        self.context_manager = ContextManager(
            history=self.history,
            swap_store=SwapStore(os.path.join(session_dir, "swap_store")),
        )

        # Re-point recall_search to the restored session's log. The tool captured
        # self._session_dir at registration time (the fresh, empty dir __init__
        # created); after a resume/reload rebind it must search the RESTORED
        # directory's conversation_full.json, not the abandoned one. Registry
        # register() overwrites by name, so re-registering replaces the instance.
        from flagscale_agent.react.tools.recall_search import RecallSearchTool
        self.tool_registry.register(RecallSearchTool(session_dir))

        # Same capture-at-registration problem for tools that captured
        # self._session_id: restore has just replaced _session_id, but the old
        # instances would keep tagging memory entries / plans with the
        # abandoned fresh session id. Re-register under the restored id.
        from flagscale_agent.react.tools.memory_write import MemoryWriteTool
        from flagscale_agent.react.tools.plan_create import PlanCreateTool
        self.tool_registry.register(MemoryWriteTool(
            self.memory, self._session_id, task_plan=self.task_plan))
        self.tool_registry.register(PlanCreateTool(self.task_plan, self._session_id))
        # Re-register the proposal tool under the restored session id (same
        # capture-at-registration issue as memory_write/plan_create above).
        self.tool_registry.register(ProposalTool(self.proposals, self._session_id))

        # Same capture-at-registration issue for the multi-agent tools: they
        # captured self._session_dir at __init__ (the fresh uuid dir) and pass
        # it as FLAGSCALE_SESSION_ROOT/FLAGSCALE_SESSION_ID through _build_env,
        # so spawned workers nest under <captured_dir>/subagents/<task_id>.
        # After a resume/reload the captured dir is the ABANDONED fresh dir, so
        # workers would nest under a stale sibling session directory instead of
        # the restored one. Re-register under the restored dir; spawn/resume are
        # always present, dispatch_many only for a non-worker (mirrors __init__).
        self.tool_registry.register(SpawnWorkerTool(session_dir=session_dir))
        self.tool_registry.register(ResumeChildTool(session_dir=session_dir))
        if not is_worker():
            self.tool_registry.register(DispatchManyTool(session_dir=session_dir))

        # Clean up the empty new session dir if it's different. The emptiness
        # predicate must ignore dotfiles (the lock file lives there) AND empty
        # subdirectories (SwapStore/TaskPlan __init__ makedirs their dirs), else
        # a fresh dir that only ever held .session.lock + swap_store/ is never
        # removed and empty shells accumulate across reloads.
        if old_session_dir != session_dir and dir_empty_except_lock(old_session_dir):
            try:
                import shutil
                shutil.rmtree(old_session_dir, ignore_errors=True)
            except Exception:
                pass

        # Opportunistic sweep: every resume/reload is a natural point to reap
        # stale empty shells (abandoned __init__ dirs from past reloads) across
        # the whole sessions root. Three-condition guard inside: empty-except-
        # lock + no live lock holder + mtime older than CLEAN_MIN_AGE_SEC.
        try:
            clean_stale_empty_sessions(self._sessions_root)
        except Exception:
            pass

        # Load persisted conversation + counters via the shared loader (the
        # worker resume path uses the same loader so the two can't diverge).
        self._load_session_data(data)

    def _check_resume(self):
        sessions = find_resumable_sessions(self._sessions_root)
        if not sessions:
            return
        resumable = [s for s in sessions if s.get("user_turns", 0) >= 1]
        if not resumable:
            return

        # Check how many need summary generation
        missing_summary = [s for s in resumable if not s.get("session_summary")]
        if missing_summary:
            print(display.dim(f"\n[resume] Generating summaries for {len(missing_summary)} session(s)..."))
            self._generate_missing_summaries(missing_summary)

        print(display.yellow(f"\n[resume] {len(resumable)} resumable session(s):"))
        for i, s in enumerate(resumable, 1):
            sid = s.get("session_id", "?")[:8]
            ts = time.strftime("%m-%d %H:%M", time.localtime(s.get("timestamp", 0)))
            turns = s.get("user_turns", 0)
            summary = s.get("session_summary", "")
            if not summary:
                summary = "(summary unavailable)"
            print(display.dim(f"  {i}. {sid}  {ts} ({turns} turns):"))
            for line in summary.strip().split("\n"):
                print(display.dim(f"     {line}"))
        print(display.dim("Type: resume <number> or resume <session_id>"))

    def _generate_missing_summaries(self, sessions: list):
        """Generate simple summaries for sessions, reading fresh from conversation file each time.
        
        This method is called on every resume/reload to generate real-time summaries.
        Uses first 2 + ... + last 2 user messages. No LLM calls, no caching.
        """
        import json as _json
        import logging
        logger = logging.getLogger(__name__)
        
        for s in sessions:
            session_dir = s.get("session_dir", "")
            if not session_dir:
                continue
            
            # Always regenerate from file (real-time refresh, no cache)
            conv_path = os.path.join(session_dir, "conversation.json")
            if not os.path.isfile(conv_path):
                continue
            
            try:
                with open(conv_path, "r", encoding="utf-8") as f:
                    conv_data = _json.load(f)
                
                user_inputs = conv_data.get("session_input_history", [])
                
                if not user_inputs:
                    # `session_input_history` only exists for sessions driven
                    # through the interactive prompt. Batch runs and resumed runs
                    # never write it,
                    # so falling back to "(no user input)" rendered a blank
                    # preview for a session that has real human turns. Recover
                    # the human's words from the message history instead —
                    # same predicate the list filter uses, so tool output and
                    # harness notices can never become the preview.
                    fallback = real_user_input(conv_data, limit=80)
                    if not fallback:
                        s["session_summary"] = "(no user input)"
                        continue
                    user_inputs = [fallback]
                
                # Use same truncation logic as _generate_session_summary
                def truncate_text(text: str, max_len=80):
                    if len(text) > max_len:
                        return text[:max_len] + "..."
                    return text
                
                lines = []
                total = len(user_inputs)
                
                if total <= 4:
                    for i, text in enumerate(user_inputs, 1):
                        lines.append(f"[{i}] {truncate_text(text)}")
                else:
                    # First 2
                    for i in range(2):
                        lines.append(f"[{i+1}] {truncate_text(user_inputs[i])}")
                    lines.append("...")
                    # Last 2
                    for i in range(total-2, total):
                        lines.append(f"[{i+1}] {truncate_text(user_inputs[i])}")
                
                summary = "\n".join(lines)
                s["session_summary"] = summary
                
            except Exception as e:
                logger.warning(f"[Missing Summary] Failed for {session_dir}: {e}")
                continue

    def _auto_resume(self, session_id: str):
        """Auto-resume a session after /reload (process restart).

        Finds the session by ID, restores it, and prints a confirmation.
        """
        import json
        sessions = find_resumable_sessions(self._sessions_root)
        target = None
        for s in sessions:
            if s.get("session_id", "").startswith(session_id):
                target = s
                break

        if not target:
            print(display.yellow(f"[reload] Session {session_id} not found, starting fresh."))
            return

        session_dir = get_session_dir(target["session_id"])
        # Concurrency guard before reading state: if another live agent holds
        # this directory, refuse. Continuing here would fork the history.
        holder = get_session_lock_holder(session_dir)
        if holder:
            err = SessionLockedError(session_dir, holder)
            print(display.red(f"\n[reload] REFUSED: {err}\n"
                              f"[reload] Stop the other agent process first, then retry /reload.\n"))
            sys.exit(1)
        # Load full conversation data (find_resumable_sessions only returns metadata)
        conv_path = os.path.join(session_dir, "conversation.json")
        try:
            with open(conv_path, "r", encoding="utf-8") as f:
                full_data = json.load(f)
        except Exception as e:
            print(display.yellow(f"[reload] Failed to load session data: {e}"))
            return

        self._restore_session(full_data, session_dir)
        print(display.yellow(
            f"\n[reload] Code reloaded successfully. Session {session_id[:8]} restored "
            f"({self.turn_count} turns, {len(self.history.messages)} messages)."
        ))
        print(display.dim("All code changes are now active.\n"))

    # ── Context injection ───────────────────────────────────────────────────

    def _inject_context(self):
        # Memory is no longer injected into system prompt (accessed via tools).
        # Plan context is only used for the dashboard line at the end.
        plan_context = self._build_plan_context()
        self._refresh_system_prompt(plan_context=plan_context)

    # ── Task-statement readings (ten viewpoints) ─────────────────────────────

    #: Env switch. Unset/false = feature off and the run is byte-identical to
    #: the pre-feature behaviour, so a batch that does not opt in is unaffected
    #: and an A/B is a single env var.
    _READERS_ENV = "FLAGSCALE_TASK_READERS"

    @staticmethod
    def _n_viewpoints() -> int:
        """Number of viewpoints actually shipped by the readers tool.

        Derived, never hardcoded: the preamble tells the agent how many
        questions it was asked, and a stale literal there would describe a
        different harness than the one that produced the block.
        """
        from flagscale_agent.react.tools.read_task_statement import VIEWPOINTS
        return len(VIEWPOINTS)

    #: How many INDEPENDENT full passes over the ten viewpoints to run.
    #:
    #: One pass is one sample of "what does this statement say, seen through ten
    #: questions". Three passes are three samples. The served endpoint is not
    #: deterministic even at temperature 0.0, so a second pass is a genuinely
    #: new draw, not a copy of the first.
    #:
    #: The binding constraint is not "more interpretations" but the viewpoints
    #: that return NOTHING FOUND — a minority of readings, concentrated in the
    #: positional_calling and interface_signature viewpoints. With independent
    #: passes, P(at least one non-empty) rises steeply from one pass to three
    #: and only marginally from three to five:
    #:     10-viewpoint mean   82.7% -> 95.4% (3) -> 98.1% (5)
    #: Three passes capture ~82% of the total gain, for 3/5 of the context.
    #:
    #: SERIAL on purpose: the extra wall-clock is
    #: accepted rather than restructuring the executor. Each pass keeps its own
    #: ten-way internal concurrency.
    #:
    #: Why 2 and not 3: the serial passes cost ~143s/179s of pure startup
    #: wall-clock before the first tool call (16-20% of a 900s budget), and the
    #: extra pass turns runs that would have finished into runs that time out.
    #: A third pass buys ~4 points of per-viewpoint recall (95.4 -> 98.1 needs 5
    #: passes; 2 sits
    #: just below the 3-pass knee) at a cost that turns finished runs into
    #: timeouts, which is a strictly worse trade on a fixed budget.
    _READERS_ROUNDS = 2

    #: Shown ONCE above the per-round blocks. It is a STATEMENT OF PROVENANCE,
    #: not an interpretation: the harness does not aggregate, vote, intersect,
    #: rank or prune anything, and this text is the only thing it adds to the
    #: raw readings. Two clauses are load-bearing and each answers a specific
    #: failure mode:
    #:
    #:   * "not three votes" — the blocks are laid out ROUND BY ROUND, which
    #:     makes them look like three ballots. Left unsaid, the natural move is
    #:     to count them, which is exactly the aggregation this design refuses.
    #:   * "may contradict each other and may be wrong" — readings include
    #:     transcription of what the statement already says AND assertions about
    #:     an axis the statement never pins (unit, precision, index base). The
    #:     latter can be neither confirmed nor refuted from the statement, so an
    #:     agent that treats them as requirements can build the wrong spec. This
    #:     is a real regression risk of handing over 3x the material, and the
    #:     statement must win.
    #:
    #: `{n}`/`{word}`/`{votes}` are filled at render time from the ACTUAL number
    #: of passes that ran: the preamble is what tells the agent how to read the
    #: blocks, so a hard-coded "three" would misdescribe a 2-pass run as a
    #: 3-ballot one — the exact aggregation this text exists to forbid.
    _READERS_PREAMBLE = (
        "HARNESS NOTE — {word} independent {pass_word} over the task statement.\n"
        "\n"
        "Above this note is the task statement. Below it are {n} SEPARATE "
        "PASSES, each one asking the same {nv} questions about that statement "
        "again, from scratch, with no knowledge of the other passes. Each pass "
        "is reproduced verbatim. Nothing has been merged, deduplicated, "
        "ranked, voted on, or filtered: deciding what any of it means is yours, "
        "not the harness's.\n"
        "\n"
        "How to use these:\n"
        "\n"
        "1. These are NOT {votes}, and the minority does not lose. A point "
        "raised in only one pass is not noise to be outvoted — it is the "
        "clearest evidence of something you might otherwise never have looked "
        "at. That is the entire purpose of these passes: to catch what a single "
        "reading of the statement cannot catch, in particular where the "
        "statement admits more than one reading.\n"
        "\n"
        "2. Where the passes disagree with each other, the disagreement is a "
        "FINDING to investigate, not a dispute to settle by counting. Go back "
        "to the statement and the environment and decide it there.\n"
        "\n"
        "3. These are UNVERIFIED RAW MATERIAL. They can contradict each other, "
        "and they can be wrong. Some of what they report is a restatement of "
        "what the statement already says; some is a claim that the statement "
        "leaves something UNSET, which the statement can neither confirm nor "
        "deny. Treat them as prompts telling you WHAT TO CHECK. The statement "
        "itself is authoritative, and your own verification is what decides.\n"
        "\n"
        "4. Before you build or decide anything, spend one turn writing down, "
        "in your own words, where the passes do not agree — most usefully: "
        "which viewpoint gave a different answer on different passes, and "
        "which viewpoint returned nothing on some passes and something on "
        "others. Then verify rather than pick.\n"
        "\n"
        "5. An UNSET is a DECISION you owe, not a note. These passes write "
        "UNSET for anything the statement fails to pin — a unit, a scale, an "
        "axis, an index base, a precision, a tie-break. The moment you deliver "
        "a value for a key those passes marked UNSET, you have silently chosen "
        "one reading of it. Settle it explicitly:\n"
        "   (a) Whatever the statement DOES pin is authoritative — never trade "
        "a fixed convention for an inferred one.\n"
        "   (b) Where the statement pins nothing, a reading DERIVED from the "
        "material (the data, the environment, a reference artifact, an "
        "identity only one reading satisfies) is a sourced reading, and it "
        "outranks merely passing the raw number through. Passing the raw "
        "value through is itself a choice — the choice that the statement's "
        "silence settles nothing — so when you already hold a derivation that "
        "says otherwise, delivering the raw value is a bet, not a default.\n"
        "   (c) A convention you merely recall is NOT a derivation and does "
        "not qualify under (b).\n"
        "   (d) So state it: for each UNSET key you deliver, say which reading "
        "you took and what decided it. If what decided it is a derivation, "
        "deliver the DERIVED value — not the raw axis point you started from. "
        "If you deliver the literal one anyway, name it as a bet and say what "
        "the derived value would have been.\n"
        "   (e) Ask this BEFORE the first value for an UNSET key is written, "
        "not at the end: under each candidate reading, what number does this "
        "deliverable take, and how far apart are those numbers on the scale "
        "the result is judged on? Write the two numbers and their gap. If you "
        "can compute that gap, you own a TEST - run it and let it decide. If "
        "you CANNOT compute it from anything you hold, then nothing you do to "
        "your own artifact can settle it: your output is self-consistent by "
        "construction, and self-consistency is not evidence about a convention "
        "you picked. That is the moment NOT to pick the reading that feels "
        "right and then confirm it against your own output - a value checked "
        "only against itself reports agreement, not correctness. Go and get an "
        "object OUTSIDE your artifact - the statement's own phrasing read "
        "again, a file in the environment, a reference implementation, a "
        "worked example, the definition in the standard the statement names - "
        "and let that decide. If no such object is reachable, say so plainly "
        "and deliver the MOST CONSERVATIVE reading, naming the gap and the "
        "value each candidate would have produced.\n"
        "\n"
        "6. When the UNSET is a SCALE, UNIT, AXIS OR INDEX BASE, do not just "
        "notice it — ENUMERATE the candidate conventions and TRY them. A scale "
        "that nothing in the statement pins is a choice among a small set of "
        "standard forms, not a blank. Write the set down, apply each candidate "
        "to the actual material, and keep the one under which the thing you "
        "were asked to report becomes VISIBLE and WELL-FORMED — a resolvable "
        "peak, a boundary that falls inside the data, an identity that holds, "
        "a spread that is small against the axis. This is a test, not a guess; "
        "if two candidates both look plausible on paper, the material decides.\n"
        "   (a) Prefer the candidate that introduces the FEWEST additional "
        "unknowns. A form that needs you to assume a second quantity before it "
        "can be evaluated has one more way to be wrong than a form that needs "
        "nothing but what you already hold; try the unknown-free form first, "
        "and only move on when the material rules it out.\n"
        "   (b) A candidate that is a monotone transform of another leaves "
        "shape-based evidence (which peaks exist, where they sit relative to "
        "each other, how sharp they are) UNCHANGED. When two candidates differ "
        "only that way, peak-finding or prominence cannot choose between them; "
        "what distinguishes them is WHERE the reported quantity LANDS on the "
        "candidate axis. Test the landing point, not the profile.\n"
        "   (c) 'The axis range looks like the usual range for this kind of "
        "data' is weak evidence and can reject the right candidate; do not let "
        "a remembered typical range outvote a candidate the material supports.\n"
        "\n"
        "7. When two readings of the statement both satisfy its literal words, "
        "prefer the one whose CHANGES ARE SMALLER AND REVERSIBLE. If one "
        "reading requires an irreversible change that reaches beyond the "
        "objects the statement actually names — rewriting a history, deleting "
        "or relocating a store, mass-renaming, discarding state — and another "
        "reading touches only what was named, take the narrower one unless the "
        "evidence specifically demands the wider. The reason is not timidity: "
        "things the statement does not name may be exactly what the result is "
        "measured against, and destroying them can make every later check "
        "unanswerable rather than merely wrong. Irreversible scope is the "
        "expensive side of a tie — break the tie toward what you can undo.\n"
        "   (a) WHAT THE NAMED STANDARD REQUIRES IS NOT 'WIDER SCOPE'. If the "
        "statement names an external standard, kit, protocol, file format or "
        "vendor spec, the elements that standard REQUIRES of the deliverable "
        "are part of what the statement asked for — they are not scope creep, "
        "and the narrow reading does NOT win by being smaller. Judge scope by "
        "what the deliverable must contain, never by counting how many bytes "
        "your preferred approach edits. A reading that omits a required "
        "element is not 'the smaller change'; it is an incomplete answer.\n"
        "   (a1) A STANDARD IS A LIST OF SUB-REQUIREMENTS, NOT ONE REQUIREMENT. "
        "Before you satisfy it, write the sub-requirements out — one line each, "
        "as many as you can enumerate — and then give the bytes that satisfy "
        "EACH of them. Satisfying the sub-requirement you happen to remember "
        "first is not satisfying the standard. Standards carry several "
        "independent elements (a fixed prefix AND a spacer AND a length bound "
        "AND an allowed-character set are four, not one), and they are checked "
        "independently: a deliverable that meets one is graded exactly as if it "
        "met none. Your memory of a standard is biased toward its most "
        "frequently cited element, so the element you did not think of is the "
        "one most likely to be the failing check. Enumerate first, satisfy "
        "second, and verify each line against the actual deliverable bytes "
        "rather than against your intention.\n"
        "   (a2) IF THE NAMED STANDARD CANNOT BE READ FROM THIS ENVIRONMENT, "
        "THAT IS NOT PERMISSION TO SATISFY LESS. A fetch may fail for reasons "
        "that have nothing to do with the standard (a blocked host, a missing "
        "client, a proxy refusal) — the requirement is still in the statement. "
        "In that case: obtain the rule from a carrier that DOES reach you — the "
        "artifact's own bytes, a reference implementation present in the "
        "environment, an installed package's own docs, or the tool run on a "
        "known input — and satisfy every sub-requirement from that reading, "
        "taking the MOST CONSERVATIVE one. Do not downgrade an unreadable "
        "requirement into a satisfied one, do not treat 'I could not open the "
        "page' as evidence that the element is not required, and do not turn a "
        "decided element into a note: it goes into the bytes. A failed read is a "
        "route problem to solve before delivery, never a licence to drop the "
        "clause and never a licence to ship it unstated.\n"
        "   (b) The narrower reading only wins where the standard is genuinely "
        "silent — where it constrains nothing on that axis. When the standard "
        "does constrain the axis, following it IS the literal statement, not "
        "an extension of it.\n"
    )

    def _readers_enabled(self) -> bool:
        raw = (os.environ.get(self._READERS_ENV) or "").strip().lower()
        return raw not in ("", "0", "false", "off", "no")

    def _auto_read_task_statement(self, query: str) -> str:
        """Run the ten-viewpoint reader `_READERS_ROUNDS` times; render verbatim.

        Returns "" (feature off, no statement, or every pass failed) so the
        caller can simply skip inserting a message. A failure here must never
        break the run: the readings are an extra input, not a precondition.

        NOTHING IS AGGREGATED. Each pass is reproduced under its own header, in
        the order it ran, and the passes are never merged, deduplicated, ranked
        or voted on. The harness's only addition is `_READERS_PREAMBLE` above
        them, which states provenance and how to read them — it does not decide
        anything. Deciding is the agent's job, and any summarisation here would
        bake the harness's judgement in where the agent could not correct it.

        Round by round (not viewpoint by viewpoint) per user ruling 2026-11-13.
        A side effect is that three parallel blocks LOOK like three ballots,
        which is why the preamble's first clause says outright that they are
        not votes.

        The passes are SERIAL on purpose (same ruling): the extra wall-clock is
        accepted in exchange for not restructuring the executor. Each pass keeps
        its own ten-way internal concurrency, so a pass costs about one
        ten-viewpoint read, not ten sequential reads.

        A pass that fails or renders nothing is skipped; the surviving passes
        are still handed over, and the render says how many ran. If every pass
        fails the whole block is dropped rather than handing the agent a header
        with no content.

        The statement is the task's own text. For a worker contract the caller
        already resolved the contract text into `query`; for a plain headless
        run `query` IS the statement. Either way we read what the agent is
        about to be given, so the readings describe the same text the agent
        sees.
        """
        if not self._readers_enabled():
            return ""
        text = (query or "").strip()
        if not text:
            return ""
        readers = getattr(self, "_task_statement_readers", None)
        if readers is None:
            return ""
        readers._task_text = text

        rounds = max(1, int(getattr(self, "_READERS_ROUNDS", 1)))
        bodies: list[str] = []
        for _ in range(rounds):
            try:
                body = readers.execute()
            except Exception as exc:  # never take the run down for an extra input
                display.warn(
                    f"task statement readers failed ({type(exc).__name__}); "
                    f"continuing without this pass"
                )
                continue
            if body and not body.startswith("ERROR"):
                bodies.append(body)
        if not bodies:
            display.warn("task statement readers produced no usable pass")
            return ""
        # Fill the preamble from the passes that ACTUALLY produced a reading:
        # the preamble is what tells the agent how many independent views it has,
        # so counting configured rounds would overstate the corroboration when a
        # pass fails, and understate the voting warning when one is all it has.
        _w = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        _used = len(bodies)
        _word = _w.get(_used, str(_used))
        preamble = self._READERS_PREAMBLE.format(
            n=_used,
            nv=self._n_viewpoints(),
            word=_word,
            pass_word=("pass" if _used == 1 else "passes"),
            votes=(f"{_word} votes" if _used != 1 else "a vote"),
        )
        if len(bodies) == 1:
            # One surviving pass: still say so, so the agent does not read a
            # single pass as the corroborated view of three.
            header = (
                f"{preamble}\n"
                f"PASSES: only 1 of {rounds} produced a usable reading; the "
                f"other(s) failed or returned nothing. Nothing was retried or "
                f"merged.\n"
            )
        else:
            header = (
                f"{preamble}\n"
                f"PASSES: {len(bodies)} of {rounds} ran to completion.\n"
            )
        parts = [header]
        for i, body in enumerate(bodies, 1):
            parts.append(
                f"\n{'#' * 70}\n"
                f"# PASS {i} of {len(bodies)} — independent, verbatim, "
                f"unmerged\n"
                f"{'#' * 70}\n\n"
                f"{body}"
            )
        return "\n".join(parts)

    #: How many independent blind-spot passes to run (slim reader mode).
    #:
    #: Five, not two. The slim pass asks ONE question (where does the statement
    #: leave an outcome-bearing point undetermined) instead of twelve, so one
    #: pass is far cheaper than a twelve-viewpoint pass. The binding constraint
    #: here is RECALL of the rare blind spot, not wall-clock: a blind spot that
    #: only one pass happens to surface is exactly the one a single reading would
    #: miss, and the union over five passes catches more of them than two. The
    #: passes run concurrently (the slim tool fans them out), so five passes cost
    #: about one pass of wall-clock, which is why the budget argument that cut
    #: the heavy reader from 3 to 2 serial passes does not apply here. The
    #: endpoint force-enables thinking server-side and
    #: a single pass over a long statement is expensive, so one pass is the
    #: cheapest unit that can still prove the region renders end-to-end. Each
    #: pass asks ONLY where the statement leaves an outcome-bearing point
    #: undetermined; the union over passes is kept, so raising this later only
    #: adds coverage, it does not change the mechanism.
    #:
    #: Set to 5, not 1: a single pass is only a mechanism-verification unit. At
    #: round 1 the region DID arrive (rounds=1 contributed=1 lines=6) but none of
    #: those six lines named the dimension the task's named standard leaves
    #: unpinned -- one sample of "what is undetermined" is one sample, and
    #: its blind spots are exactly the ones a second reading would have added. So
    #: the recall floor this comment already states (RECALL, not wall-clock) was
    #: being violated by the setting itself. Cost is unchanged where it matters:
    #: `read_blindspots()` fans every round out on one ThreadPoolExecutor under a
    #: SINGLE shared 90 s deadline, so five passes cost one pass of wall-clock and
    #: a slow straggler is counted timed_out instead of extending the tail.
    _BLINDSPOT_ROUNDS = 5

    def _auto_read_blindspots(self, query: str, background: bool = False) -> str:
        """Compute the blind-spot region for the system prompt, or "".

        Runs the slim blind-spot reader `_BLINDSPOT_ROUNDS` times and unions the
        lines. Returns a rendered region string ready to drop into the system
        prompt, or "" when the feature is off, there is no statement, or no pass
        found a genuine blind spot. Never raises: an extra input must not take
        the run down.

        This REPLACES the old behaviour of injecting the twelve-viewpoint
        readings as pinned user turns. The blind spots live in the system prompt
        instead (a resident region the agent cannot skip past), which is the
        point of the slim mode: the readings were measured to arrive and never
        be opened, so the signal now rides the one channel that is in front of
        the model on every turn.

        NON-BLOCKING BY DEFAULT (measured 2026-11-24). This read costs one
        forced-thinking LLM call whose latency is HEAVY-TAILED: the same prompt
        on the same endpoint measured 254.8s once and >510s on a second run.
        Blocking the run's start on it therefore loses the whole blind-spot
        region whenever the tail is long — measured twice in production as
        `timed_out=1 lines=0`, with the region silently absent. Pass
        `background=True` (the production path) to spawn the read on a daemon
        thread and return "" immediately; `_poll_blindspot_ready()` adopts the
        result at the next turn boundary, so the region still lands in the
        system prompt — just not before the first turn.
        """
        if not self._readers_enabled():
            return ""
        text = (query or "").strip()
        if not text:
            return ""
        readers = getattr(self, "_task_statement_readers", None)
        if readers is None:
            return ""
        readers._task_text = text
        rounds = max(1, int(getattr(self, "_BLINDSPOT_ROUNDS", 1)))

        if background:
            # HEAVY-TAILED READ (minutes, with a long tail on the same
            # prompt/endpoint): never block the run's start on it. Spawn on
            # a daemon thread; _poll_blindspot_ready() adopts the result at the
            # next turn boundary. The thread owns its own exceptions.
            self._blindspot_thread_result = None
            self._blindspot_thread_done = False

            def _worker():
                try:
                    self._blindspot_thread_result = self._auto_read_blindspots(
                        text, background=False)
                except Exception:  # never propagate out of a daemon thread
                    self._blindspot_thread_result = ""
                finally:
                    self._blindspot_thread_done = True

            t = threading.Thread(target=_worker, daemon=True,
                                 name="blindspot-reader")
            t.start()
            display.warn(
                "[blind-spot reader] started in background (non-blocking); "
                "region is adopted at the next turn boundary")
            return ""

        try:
            lines = readers.read_blindspots(rounds=rounds)
        except Exception as exc:  # never take the run down for an extra input
            display.warn(
                f"[blind-spot reader] failed ({type(exc).__name__}); "
                f"continuing without the blind-spot region"
            )
            return ""
        # ALWAYS emit one diagnostic line, even when the region is empty. An
        # empty union has three distinct causes (every pass found nothing /
        # every pass timed out / every pass errored) that are byte-identical in
        # the rendered prompt; without this line an empty region is silent and
        # indistinguishable from "the mechanism never ran". Counts only — never
        # the task text — so nothing from the statement leaks into the log.
        stats = getattr(readers, "_last_blindspot_stats", None) or {}
        display.warn(
            "[blind-spot reader] "
            f"rounds={stats.get('rounds', rounds)} "
            f"contributed={stats.get('contributed', 0)} "
            f"empty={stats.get('empty', 0)} "
            f"errored={stats.get('errored', 0)} "
            f"timed_out={stats.get('timed_out', 0)} "
            f"lines={stats.get('lines', len(lines))}"
        )
        if not lines:
            return ""
        return self._render_blindspot_region(lines, rounds)

    @staticmethod
    def _render_blindspot_region(lines: list[str], rounds: int) -> str:
        """Render the blind-spot lines as a system-prompt region.

        The region states its own provenance (how it was produced, that it is
        unverified raw material, and that the statement is authoritative) so the
        agent does not read it as a settled spec. It is a union of independent
        passes, not a vote — a point raised once stays.
        """
        body = "\n".join(f"  • {ln}" for ln in lines)
        return (
            "BLIND SPOTS IN THIS TASK (resident reminder — read before you "
            "decide anything).\n"
            f"The task statement was read {rounds} times, independently, each "
            "pass asked ONLY where the statement leaves a point that (a) the "
            "text does not pin and (b) changes the delivered bytes depending on "
            "how it is settled. The lines below are the UNION of what those "
            "passes found — not a vote, so a point raised by one pass stays. "
            "They are UNVERIFIED raw material — and they are ONE extra "
            "sample, not a spec: the statement itself is authoritative, and "
            "your own verification decides. A WRONG line is worse than no "
            "line at all. A point listed wrongly does not sit there harmlessly "
            "— it reads like a confident instruction, it is stated with the "
            "same tone as a real requirement, and it will steer your bytes to "
            "the wrong side while you feel informed rather than warned. "
            "Silence would at least have left you to work the point out from "
            "the statement. So RECEIVE each line critically and SCREEN it "
            "before you act on it: does the statement really leave this open, "
            "or does it already pin it? Is the anchor, side or direction the "
            "line quotes really the one the delivered bytes must land on, or "
            "is that the reader's paraphrase of it? If a line fails either "
            "test, DISCARD it and say so — being listed here is not evidence "
            "that the point exists. Never settle a detail a particular way "
            "merely because a line below named that way. What each line is "
            "good for is the same thing a second opinion is good for: it may "
            "surface a point you would otherwise have missed, and it is on you "
            "to decide whether it survives. Each line is a point to settle "
            "DELIBERATELY, not a fact to copy; the deliverable field it lands "
            "in is named so you can check it against your actual output.\n"
            f"{body}"
        )

    def _poll_blindspot_ready(self) -> bool:
        """Adopt a finished background blind-spot read into the system prompt.

        Called at turn boundaries. Returns True when this call adopted a
        non-empty region (the caller may then refresh the system prompt); False
        when the read is still running, already adopted, or produced nothing.

        COMPATIBILITY: a run that did not opt into the readers never spawns the
        background read, so neither state attribute is ever set; every access
        here is getattr-guarded and the reader gate is re-checked, so the
        method is a cheap no-op (returns False) for such a run and its bytes are
        unchanged.

        Idempotent: once adopted, `_blindspot_thread_result` is cleared so a
        later turn cannot re-render the same region.
        """
        if not self._readers_enabled():
            return False
        if not getattr(self, "_blindspot_thread_done", False):
            return False
        region = getattr(self, "_blindspot_thread_result", None) or ""
        # Consume exactly once, whether or not it produced a region.
        self._blindspot_thread_done = False
        self._blindspot_thread_result = None
        if not region or region == self._blindspot_block:
            return False
        self._blindspot_block = region
        # ALSO announce it in the conversation, not only in the system prompt.
        # A resident system-prompt region is easy to scroll past: the failure
        # mode of the previous design was exactly this — the readings
        # were delivered and NEVER opened (0 of 4008 reading-unique 8-grams in
        # the assistant output). A one-line user turn at the moment the region
        # becomes available tells the model, in its own stream, that the reading
        # exists and what it is for. Kept short and non-authoritative so it does
        # not compete with the task text; the region itself stays the content.
        try:
            self.history.append({
                "role": "user",
                "content": (
                    "[blind-spot reader] A background read of the task "
                    "statement has finished. Its findings are now in a "
                    "resident region of your system prompt titled "
                    "'BLIND SPOTS IN THIS TASK'. Read it before you settle "
                    "any detail it names: each line is a point the statement "
                    "leaves undetermined that CHANGES the delivered bytes "
                    "depending on how you settle it. Treat it as ONE extra "
                    "sample, not a spec: screen each line against the "
                    "statement and discard the ones that do not hold — a "
                    "wrongly listed point reads like a requirement and will "
                    "steer your bytes to the wrong side, which is worse than "
                    "having no line at all. It is unverified raw "
                    "material — the task statement is authoritative, and your "
                    "own verification decides."
                ),
                "_pin": True,
            })
        except Exception:
            pass  # announcing must never break the adoption
        return True

    def _build_plan_context(self) -> str:
        active = self.task_plan.get_active()
        if not active:
            return ""
        steps = active.get("steps", [])
        icons = {"pending": "⬜", "doing": "🔄", "done": "✅", "skipped": "⏭", "blocked": "🚫"}
        lines = [f'<active-plan title="{active.get("title", "")}">']
        # The agent's own prohibitions, directly after the title and BEFORE the
        # step list. Tagged so the dashboard consumer (prompt_builder
        # _build_dashboard) can extract and render the block per-turn — a bare
        # block here is silently dropped by the dashboard's tag-based parser
        # (reviewer finding N1: only title/steps/hypothesis survive).
        lines.append("<current-forbidden>")
        lines.extend(self.task_plan._forbidden_lines(active))
        lines.append("</current-forbidden>")
        # Plan-level problem model (the agent's CURRENT hypothesis). Rendered in
        # full — never truncated — so the dashboard can carry it permanently.
        # Absent/empty thinking omits the block entirely (byte-identical to the
        # pre-hypothesis behavior).
        thinking = (active.get("thinking") or "").strip()
        if thinking:
            lines.append("<current-hypothesis>")
            lines.append(thinking)
            lines.append("</current-hypothesis>")
        current_step = None
        for s in steps:
            icon = icons.get(s.get("status", "pending"), "?")
            title = s.get("title", "") or s.get("description", "")
            notes = s.get("notes", "")
            status = s.get("status", "pending")
            if status in ("done", "skipped"):
                # A closed step carries identity + its evidence, never its notes:
                # per-turn, 100% of this block's cost was closed-step notes
                # (199KB of 205KB on a 32-step plan) while the notes' purpose
                # had already been served. Evidence stays — it is the only
                # record of what was checked before the close, and the full
                # notes are recoverable with plan_status(step_id=N).
                icon = icons.get(s.get("status", "pending"), "?")
                line = f"  [{icon}] Step {s.get('id', '?')}: {title}"
                # Identity line only (never the closed step's notes), then its
                # evidence — the same shape every other step line uses here.
                ev = s.get("verification") or []
                if ev:
                    first = ev[0].strip().replace("\n", " ")
                    from flagscale_agent.react.plan import _CLOSED_EVIDENCE_MAX

                    if len(first) > _CLOSED_EVIDENCE_MAX:
                        first = first[:_CLOSED_EVIDENCE_MAX].rstrip() + " …"
                    line += f"  Evidence: ✓ {first}"
                    if len(ev) > 1:
                        line += f" (+{len(ev) - 1} more)"
                # Standing rules must outlive the step that installed them: the
                # Frame step closes during planning, Review/RSI at the end, and a
                # rule written into their acceptance used to vanish at that
                # moment while the agent's self-authored forbidden list kept
                # re-rendering every turn — the self-authored ban then outlived
                # the constraint meant to bound it. Mirrors plan.py's
                # _closed_step_line; both sites are pinned by
                # tests/test_standing_acceptance_survives_close.py.
                from flagscale_agent.react.plan import _norm_standing

                for item in _norm_standing(s.get("standing_acceptance")):
                    line += f"\n      ⊹ {item}"
            else:
                line = f"  [{icon}] Step {s.get('id', '?')}: {title}"
                if notes:
                    line += f"\n      notes: {notes}"
                # The acceptance criteria are what this step will be judged
                # against — injecting them ONLY while the step is live is the
                # other half of the slimming: before, a live step's criteria
                # were never shown while a closed step's commentary was.
                for item in (s.get("acceptance") or []):
                    line += f"\n      accept: {item}"
            lines.append(line)
            if status in ("pending", "doing") and current_step is None:
                current_step = s
        lines.append("</active-plan>")
        # Add explicit advancement instruction
        if current_step:
            step_id = current_step.get("id", "?")
            lines.append(
                f"\n→ Focus on Step {step_id}. When done, call: "
                f"plan_update(action='step_done', step_id={step_id})"
            )
        return "\n".join(lines)

    # ── Startup ─────────────────────────────────────────────────────────────

    def _startup_hints(self) -> list[str]:
        hints = []
        sessions = find_resumable_sessions(self._sessions_root)
        if sessions:
            hints.append(f"{len(sessions)} resumable session(s) - use /resume to restore")
        # Surface unreviewed harness-improvement proposals at startup (not in the
        # dashboard) so a long-pending one is visible before the next wrap-up.
        try:
            n_open = self.proposals.open_count()
        except Exception:
            n_open = 0
        if n_open:
            hints.append(
                f"{n_open} open improvement proposal(s) awaiting review - "
                "will be re-reported at wrap-up"
            )
        return hints

    def _check_proxy(self):
        proxy_vars = [v for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY") if os.environ.get(v)]
        if proxy_vars:
            print(display.dim(f"Proxy detected: {', '.join(proxy_vars)}"))

    # ── Auto-continue ──────────────────────────────────────────────────────

    def _get_last_assistant_text(self) -> str:
        for msg in reversed(self.history.messages):
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                    return "".join(texts)
        return ""

    # ── User path confirmation ────────────────────────────────────────────

    # ── React loop ──────────────────────────────────────────────────────────

    def _react_loop(self):
        """Kernel-based react loop."""
        # Turn boundary: adopt a finished background blind-spot read so the
        # region lands in the system prompt from this turn onward.
        try:
            if self._poll_blindspot_ready():
                display.warn(
                    "[blind-spot reader] region adopted into the system prompt")
                self._refresh_system_prompt(
                    plan_context=self._build_plan_context(), bump_turn=False)
        except Exception:
            pass  # adopting the region must never break a turn
        self.turn_count += 1
        self._turn_start = time.time()
        self._interrupted = False
        self._turn_iteration_count = 0
        self._context_pressure_warned = False

        result = self._kernel.run_turn()

        self._interrupted = result.interrupted
        self._session_input_tokens += result.input_tokens
        self._session_output_tokens += result.output_tokens
        self._turn_iteration_count = result.iterations
        display.turn_summary(self.turn_count, result.elapsed, result.input_tokens, result.output_tokens,
                             session_input_tokens=self._session_input_tokens,
                             session_output_tokens=self._session_output_tokens,
                             usage_unknown_calls=getattr(result, "usage_unknown_calls", 0))

    def _on_kernel_response(self, response: dict):
        """Called by Kernel after LLM response is appended to history."""
        pass

    def _on_kernel_tool_results(self, tool_calls: list, results: list):
        """Called by Kernel after tool execution and guard checks."""
        # Track tool calls
        for tc in tool_calls:
            self._last_tool_calls_deque.append(tc["name"])
        self._total_iterations += 1

        # Count evicted messages (dashboard gauge: shows the agent how much
        # context it has already swapped out this session).
        for tc in tool_calls:
            if tc["name"] == "evict":
                n = (tc.get("arguments") or {}).get("indexes") or []
                try:
                    self._evict_count += len(n)
                except TypeError:
                    pass

        # Rebuild the system prompt ONLY on plan-tool usage (turn boundaries
        # already refresh it via _inject_context). The dashboard lives at the
        # tail of the system prompt, AFTER the provider's cache breakpoint on
        # the static section — an intra-turn rebuild changes those bytes on
        # every request and invalidates the entire cached conversation prefix
        # (observed: cache_read collapsing to the static section alone).
        # Degrade silently on failure: a dashboard hiccup must never crash
        # the turn.
        # Also adopt a finished background blind-spot read HERE, at the tool
        # boundary, not only at the turn boundary in _react_loop. A single-shot
        # run executes MANY tool iterations inside ONE turn, so the turn boundary
        # can arrive after the run is already over (the background read
        # finished with `contributed=1 lines=5` but `region adopted` never
        # logged, because the whole turn never returned). The tool boundary fires
        # inside the turn, which is exactly when the region must land.
        try:
            if self._poll_blindspot_ready():
                display.warn(
                    "[blind-spot reader] region adopted into the system prompt")
                self._refresh_system_prompt(
                    plan_context=self._build_plan_context(), bump_turn=False)
        except Exception:
            pass  # adopting the region must never break a turn
        try:
            if any(tc["name"] in ("plan_create", "plan_update", "plan_status")
                   for tc in tool_calls):
                plan_context = self._build_plan_context()
                self._refresh_system_prompt(plan_context=plan_context)
        except Exception:
            pass

        # Context pressure warning is handled by ContextPressureGuard - no duplicate check here

        self._tool_call_cache = {}
        print()
        # Periodic durable save. A timeout kill delivers SIGTERM and then
        # SIGKILL after a ~1s grace window; the SIGTERM handler alone cannot
        # finish serializing a 300-350KB conversation inside that window
        # (a timed-out run left ZERO conversation.json — not even a .tmp — with
        # agent_exec overshooting the budget by only ~0.2s, i.e. it died inside
        # the grace window). Saving at turn boundaries alone therefore loses the whole
        # run whenever the kill lands mid-turn, so also checkpoint on a fixed
        # interval taken from tool callbacks (the only per-action hook).
        self._maybe_periodic_save()



    def _inject_message(self, msg: str):
        """Inject a guard block/escalate message into conversation history.

        v4: This is now ONLY called for block/escalate verdicts.
        Soft inject goes through _append_advisory instead.
        """
        self.history.append({"role": "user", "content": msg})

    def _append_advisory(self, msg: str):
        """Append a soft guard advisory to the last tool_result in history.

        v4: Instead of creating an independent user message (which pollutes
        conversation history and hijacks LLM attention), advisory messages are
        appended to the most recent tool_result. This makes them:
        - Lower priority (tool output, not user instruction)
        - Non-persistent (scroll out with tool results naturally)
        - Non-confusing (LLM treats as supplementary info, not a command)

        Handles both OpenAI format (role=tool, content=str) and
        Anthropic format (role=user, content=[{type: tool_result, ...}]).
        Falls back to a lightweight user message if no tool_result exists.
        """
        # NOTE: Do NOT call display.guard_inject(msg) here - the caller
        # (kernel.py _handle_guard_verdict) already displays it. Calling here
        # would produce duplicate display on terminal.
        
        advisory_suffix = (
            f"\n\n---\n"
            f"[Guard Advisory - note but do not respond to this, prioritize tool results and user requests]\n"
            f"{msg}"
        )
        messages = self.history.get_messages()

        # Search backwards for the most recent tool_result message
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]

            # OpenAI format: {"role": "tool", "content": "..."}
            if m.get("role") == "tool" and isinstance(m.get("content"), str):
                m["content"] += advisory_suffix
                return

            # Anthropic format: {"role": "user", "content": [{"type": "tool_result", ...}]}
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                # Find last tool_result block in the content list
                for j in range(len(m["content"]) - 1, -1, -1):
                    block = m["content"][j]
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        # Append to content field of the tool_result
                        if isinstance(block.get("content"), str):
                            block["content"] += advisory_suffix
                        elif isinstance(block.get("content"), list):
                            # Content is a list of blocks, add a text block
                            block["content"].append({
                                "type": "text",
                                "text": advisory_suffix,
                            })
                        else:
                            block["content"] = advisory_suffix
                        return
                # If this user message has no tool_result blocks, keep searching
                continue

            # Stop searching if we hit an assistant message (do not go past the
            # current turn boundary)
            if m.get("role") == "assistant":
                break

        # Fallback: no tool_result found (e.g., pre-guard at turn start).
        # Use a lightweight system-scoped message that will not be confused with
        # user instructions.
        self.history.append({
            "role": "user",
            "content": f"[GUARD ADVISORY - note but do not respond to this, "
                       f"prioritize tool results and user requests]\n{msg}",
        })

    def _get_all_schemas(self) -> list[dict]:
        """Return all tool schemas (no phase filtering)."""
        return self.tool_registry.to_schemas(self.provider.schema_format)


    # ── LLM streaming ──────────────────────────────────────────────────────

    def _call_llm_stream(self, messages, schemas, force_tool=False,
                         thinking_cap_override=None):
        content_parts = []
        tool_calls = []
        tool_calls_by_id = {}
        current_tool = None
        stream_truncated = False
        reasoning_only = False
        thinking_capped = False
        # Which source actually tripped the cap. Three independent sites below
        # set `capped_now` (token counter, in-stream wall clock, per-event
        # watchdog); they used to share ONE print message that hard-coded
        # `cap_budget`. Under force_tool, cap_budget is deliberately 0, so a
        # wall-clock abort printed the self-contradictory "0 token cap" and sent
        # every trajectory analysis after the wrong root cause. Carry the reason.
        _cap_reason = ""
        usage = {}
        self._streaming_in_code_block = False

        # ── Runtime thinking cap (see thinking_cap.py) ──
        # Abort a monolithic thinking stream once it reaches
        # config.thinking_budget estimated tokens. cap_budget <= 0 disables
        # the cap entirely (default config → behavior identical to before).
        # Only trips while the response is PURE thinking: once text or tool
        # calls exist, the response already has visible output and aborting
        # would only truncate genuine work.
        #
        # force_tool exemption: the endpoint forces thinking ON server-side, so
        # a forced call still
        # thinks FIRST — and both caps abort the stream during that thinking,
        # so the mandatory tool call is never reached and the enforcement is
        # toothless (two caps fired, acts stayed at 2). When the escalation
        # ladder demands a tool call, the caps must stand down: the model is
        # already forced to end its turn with a tool call, so letting the
        # thinking finish is bounded by the server-side max_tokens.
        #
        # Squeeze override: when the kernel's
        # escalation ladder reaches the HARD STOP rung and STILL no
        # write/edit has landed, it sets self._thinking_cap_override (e.g.
        # 3000). The override WINS over the force_tool exemption (order
        # matters below): a squeezed 3000-token budget that actually fires
        # is the mechanism; an exemption that disables the cap entirely
        # just re-creates the unlimited-thinking failure it was meant to
        # fix. Once a write/edit succeeds the kernel clears the override
        # and the budget returns to the configured value.
        from flagscale_agent.react.thinking_cap import ThinkingCapCounter
        # The override arrives as a CALL kwarg (kernel.py forwards it), not
        # as an instance attribute: the HARD STOP rung lives on the KERNEL
        # instance, so getattr(self, ...) here reads the AGENT instance and
        # always reads None (override set on kernel, cap_budget still 0 →
        # "0 token cap").
        _sq = thinking_cap_override
        if _sq and _sq > 0:
            cap_budget = int(_sq)
        elif force_tool:
            cap_budget = 0
        else:
            cap_budget = getattr(self.config, "thinking_budget", 0) or 0
        thinking_counter = ThinkingCapCounter()

        # ── Intra-stream degenerate-repeat breaker (thinking channel) ──
        # The kernel's windowed repeat detector sees ONE fingerprint per
        # RESPONSE (assistant content), so it is blind to a model that
        # degenerates INSIDE a single response. A degenerate log reaches many
        # thousands of lines whose tail holds a handful of filler phrases
        # repeated a few hundred times each, with ZERO tool calls and ZERO turn
        # boundaries — one unbounded THINKING stream emitting a 4-line cycle. The kernel saw a single response, nothing
        # fired, and the wall burned to the deadline with no deliverable.
        # Calibrated on that log: the degenerate region shows <=6 distinct
        # non-empty lines in a 16-line window (longest line 18 chars), while
        # genuine reasoning shows 16 distinct in the same window (longest line
        # 583 chars). 0 disables.
        _intra_window = self.INTRA_STREAM_REPEAT_WINDOW
        _intra_distinct_max = self.INTRA_STREAM_REPEAT_DISTINCT_MOST
        _intra_lines = []
        _intra_buf = ""
        intra_degenerate = False

        # Call-shape compatibility: the unforced call must keep its exact
        # 2-arg form — forwarding the kwarg unconditionally breaks callers whose
        # patched providers use 2-arg lambdas (TypeError). The flag rides only
        # when armed.
        if force_tool:
            stream = retry_with_backoff(
                lambda: self.provider.chat_stream(messages, schemas,
                                                  force_tool=True),
                max_retries=3,
            )
        else:
            stream = retry_with_backoff(
                lambda: self.provider.chat_stream(messages, schemas),
                max_retries=3,
            )

        thinking_cleared = False
        streaming_trailing_newlines = 0
        streaming_started = False
        sentinel_stripper = display.SentinelStripper()
        thinking_text = ""
        thinking_signature = ""
        # In-stream wall clock for the pure-thinking cap (IN_STREAM_THINKING_WALL_SEC)
        # Started at stream creation, NOT at the first thinking delta: an
        # endpoint that accepts the request and then returns nothing (or only
        # keep-alive chunks) would otherwise never start the clock, so the cap
        # could not fire on the exact case it exists for. In practice a stream
        # can go silent for several minutes mid-response, so silence is the
        # dominant failure mode.
        _stream_t0 = time.time()

        def compress_newlines(text, trailing_from_prev, is_first):
            if not text:
                return text, trailing_from_prev
            if is_first:
                text = text.lstrip('\n')
                if not text:
                    return text, 0
            if trailing_from_prev > 0:
                leading = 0
                for ch in text:
                    if ch == '\n':
                        leading += 1
                    else:
                        break
                total_trailing = trailing_from_prev + leading
                if total_trailing > 2:
                    text = '\n\n' + text[leading:]
            new_trailing = 0
            for ch in reversed(text):
                if ch == '\n':
                    new_trailing += 1
                else:
                    break
            if new_trailing > 2:
                text = text[:len(text) - new_trailing + 2]
                new_trailing = 2
            return text, new_trailing

        max_stream_retries = 2

        # ── Wall-clock watchdog for a SILENT stream ──
        # The event loop below cannot police connection silence: the SSE
        # decoder discards keep-alive/comment lines, so a socket that stops
        # producing data frames delivers ZERO events and the loop body never
        # runs. Only a watchdog that closes the stream from another thread can
        # break a blocking read. It fires only while the response is still
        # pure-thinking (no visible text, no tool calls) so genuine long
        # generations are never touched.
        _wd_done = threading.Event()
        # Self-terminating: the thread must never outlive the call, including on
        # exception paths that skip the explicit stop below. It therefore holds
        # only a WEAK reference to the stream when the iterator supports one and
        # exits as soon as the stream is garbage-collected — a lingering thread
        # would make a later multiprocessing test fork a multi-threaded process.
        # Plain iterators (list_iterator etc.) do not support weak references;
        # the explicit stop on the return path covers them.
        try:
            _stream_ref = weakref.ref(stream)
        except TypeError:
            def _stream_ref():
                return stream
        _silence_state = {"tripped_at": None}

        # force_tool exemption for the silence watchdog too (same failure mode
        # as the token cap above): the endpoint forces thinking
        # ON, the watchdog would close the stream mid-thinking, and the
        # mandatory tool call would never be reached.
        # Squeeze override wins (same ordering as cap_budget above): when the
        # kernel has squeezed the thinking budget to a small token floor, the
        # in-stream wall watchdog must not stand down entirely — a 3000-token
        # budget still needs a wall bound so a slow endpoint cannot out-wait
        # the squeeze. Scale it from the configured wall by the same ratio as
        # the token budget, with a hard floor of 90s.
        # Same channel fix as cap_budget above: read the override from the
        # call kwarg, not from the agent instance (the HARD STOP rung sets it
        # on the KERNEL — getattr(self) here always saw None).
        _sq = thinking_cap_override
        if _sq and _sq > 0:
            _base = getattr(self.config, "thinking_budget", 0) or 0
            _ratio = (float(_sq) / float(_base)) if _base > 0 else 0.0
            _wd_limit = max(90, int(self.IN_STREAM_THINKING_WALL_SEC * _ratio)) \
                if _ratio > 0 else 90
        else:
            # FORCE_TOOL EXEMPTION, BOUNDED.
            # The exemption exists for a structural reason: the endpoint forces
            # thinking ON server-side, so a forced call still thinks first, and
            # the normal 240s wall cap would abort that thinking before the
            # mandatory tool call was ever reached — the enforcement would be
            # toothless.
            # But an UNBOUNDED exemption is a bigger loss: one saturated step
            # can emit max_output_tokens in ~800s (a large share of a typical
            # task budget), and the turn then burns more zero-token steps to the
            # wall with the cap stood down. Aborting that filler cannot hurt the forced tool call: the
            # call is emitted as tool_use deltas, which set tool_calls and
            # disarm every wall cap below anyway. So force_tool keeps a REAL
            # limit — the generous ratio-scaled one, not 0.
            # Explicit ceiling on the exemption: 480s is the operational bound
            # (one saturated step eats ~800s before the wall). Scaling by 2 off
            # IN_STREAM_THINKING_WALL_SEC would drag
            # this bound along whenever the normal wall is raised (240→360
            # would make it 720s, leaving 180s of a 900s budget), so the
            # exemption is pinned to its own constant instead.
            _wd_limit = (min(self.FORCE_TOOL_WALL_CEIL_SEC,
                             max(90, int(self.IN_STREAM_THINKING_WALL_SEC * 2)))
                         if force_tool else self.IN_STREAM_THINKING_WALL_SEC)

        def _silence_watchdog():
            limit = _wd_limit
            if limit <= 0:
                return
            while not _wd_done.wait(1.0):
                target = _stream_ref()
                if target is None:
                    return  # stream released -> the consuming call is over
                if (time.time() - _stream_t0) < limit:
                    continue
                if content_parts or tool_calls or thinking_capped:
                    return
                _silence_state["tripped_at"] = time.time() - _stream_t0
                try:
                    target.close()
                except Exception:
                    pass
                return

        if _wd_limit > 0:
            _wd = threading.Thread(
                target=_silence_watchdog, name="stream-silence-watch",
                daemon=True)
            _wd.start()

        for _stream_attempt in range(1 + max_stream_retries):
            try:
                for event in stream:
                    if not thinking_cleared:
                        display.thinking_done()
                        thinking_cleared = True
                    # ── In-stream wall-clock cap, evaluated on EVERY event ──
                    # The same cap is also checked inside the thinking branch,
                    # but that placement is structurally blind to the failure
                    # it targets: the provider loop above is a blocking socket
                    # read, so when the endpoint goes SILENT no thinking delta
                    # is dispatched and the per-delta check never runs: the
                    # timestamps simply stop and resume minutes later, with the
                    # per-delta wall-clock branch (240s) never firing.
                    #
                    # This event-level check covers the case where the endpoint
                    # keeps sending REAL chunks (usage/empty deltas) but no
                    # visible output. It does NOT cover pure connection silence:
                    # the SSE decoder discards comment/keep-alive lines (`:`
                    # prefixed) and emits nothing for them, so a silent socket
                    # delivers zero events and this loop never iterates. The
                    # watchdog thread started above closes the stream to break
                    # that state.
                    if (not thinking_capped and not content_parts
                            and not tool_calls and _stream_t0 is not None
                            and _wd_limit > 0
                            and time.time() - _stream_t0 >= _wd_limit):
                        capped_now = True
                        _cap_reason = (
                            f"{_wd_limit}s no-output watchdog cap")
                        thinking_capped = True
                        reasoning_only = True
                        if display.thinking_enabled():
                            display._write(
                                display.dim(
                                    f"\n[thinking stream ran "
                                    f"{time.time() - _stream_t0:.0f}s of wall clock "
                                    f"with no visible output — aborting this stream]"
                                )
                            )
                        try:
                            stream.close()
                        except Exception:
                            pass
                        break
                    if event["type"] == "text":
                        # Keep the RAW text for the kernel's completion gate...
                        content_parts.append(event["content"])
                        # ...but strip completion sentinels from what reaches the
                        # screen, so a gate-blocked [TASK_COMPLETE] never shows up
                        # with authority before the gate runs (kernel prints the
                        # authoritative marker only once completion is accepted).
                        text = sentinel_stripper.feed(event["content"])
                        if not text:
                            continue
                        text, streaming_trailing_newlines = compress_newlines(
                            text, streaming_trailing_newlines, not streaming_started)
                        if text:
                            streaming_started = True
                        if display._use_color():
                            fence_count = text.count("```")
                            if self._streaming_in_code_block:
                                text = display.cyan(text)
                            elif "```" in text:
                                text = display.render_markdown(text)
                            else:
                                text = display.blue(text)
                            if fence_count % 2 == 1:
                                self._streaming_in_code_block = not self._streaming_in_code_block
                        display._write(text)
                    elif event["type"] == "tool_start":
                        # Clear thinking spinner on first tool call
                        if not thinking_cleared:
                            display.thinking_clear()
                            thinking_cleared = True
                        current_tool = {
                            "id": event["id"],
                            "name": event["name"],
                            "arguments_json": "",
                        }
                        tool_calls.append(current_tool)
                        if event["id"]:
                            tool_calls_by_id[event["id"]] = current_tool
                    elif event["type"] == "tool_delta":
                        delta_id = event.get("id", "")
                        target = tool_calls_by_id.get(delta_id, current_tool) if delta_id else current_tool
                        if target:
                            target["arguments_json"] += event["arguments_delta"]
                    elif event["type"] == "reasoning_only":
                        if not content_parts and not tool_calls:
                            reasoning_only = True
                    elif event["type"] == "thinking":
                        thinking_text += event["content"]
                        if display.thinking_enabled():
                            if display._use_color():
                                display._write(display.dim(event["content"]))
                            else:
                                display._write(event["content"])
                        # ── Runtime cap check ──
                        if not thinking_capped and not content_parts and not tool_calls:
                            thinking_counter.add(event["content"])
                            capped_now, _capped_at = thinking_counter.state(cap_budget)
                            if capped_now:
                                _cap_reason = (f"{cap_budget} token cap"
                                               if cap_budget > 0 else
                                               "runtime cap (token budget disabled)")
                            # ── In-stream wall-clock cap (see
                            # IN_STREAM_THINKING_WALL_SEC) ──
                            # Token-based caps cannot fire on slow endpoints
                            # (~4.6 tok/s served: a 16384-token budget is
                            # ~2000s of wall). Judge TIME since the stream
                            # began emitting pure thinking; abort at the cap.
                            if not capped_now:
                                if _stream_t0 is None:
                                    _stream_t0 = time.time()
                                if (self.IN_STREAM_THINKING_WALL_SEC > 0
                                        and time.time() - _stream_t0
                                        >= self.IN_STREAM_THINKING_WALL_SEC):
                                    capped_now = True
                                    _cap_reason = (
                                        f"{self.IN_STREAM_THINKING_WALL_SEC}s "
                                        f"in-stream wall cap")
                            # ── Intra-stream degenerate-repeat breaker ──
                            # Detect an unbounded filler cycle inside ONE
                            # thinking stream, per completed line, and abort it
                            # instead of letting it consume the wall clock.
                            if _intra_window > 0:
                                _intra_buf, _fired = _intra_stream_update(
                                    _intra_buf, event["content"],
                                    _intra_lines,
                                    _intra_window, _intra_distinct_max,
                                    self.INTRA_STREAM_CHAR_COLLAPSE_MIN_RUN,
                                    self.INTRA_STREAM_CYCLE_TAIL_CHARS,
                                    self.INTRA_STREAM_CYCLE_DISTINCT_MAX,
                                )
                                if _fired == 1:
                                    intra_degenerate = True
                                    if display.thinking_enabled():
                                        display._write(
                                            display.dim(
                                                "\n[char-collapse in thinking "
                                                f"stream — run of one byte >= "
                                                f"{self.INTRA_STREAM_CHAR_COLLAPSE_MIN_RUN}"
                                                " — aborting this stream]"
                                            )
                                        )
                                elif _fired == 2:
                                    intra_degenerate = True
                                    if display.thinking_enabled():
                                        display._write(
                                            display.dim(
                                                "\n[intra-stream filler cycle in "
                                                "thinking stream — single line, "
                                                f"{self.INTRA_STREAM_CYCLE_TAIL_CHARS} "
                                                f"chars with <= "
                                                f"{self.INTRA_STREAM_CYCLE_DISTINCT_MAX}"
                                                " distinct bytes — aborting this stream]"
                                            )
                                        )
                                elif _fired == 3:
                                    intra_degenerate = True
                                    if display.thinking_enabled():
                                        display._write(
                                            display.dim(
                                                "\n[intra-stream degenerate repeat "
                                                f"detected ({_intra_window} lines, "
                                                f"{len(set(_intra_lines))} distinct)"
                                                " — aborting this stream]"
                                            )
                                        )
                                if intra_degenerate:
                                    try:
                                        stream.close()
                                    except Exception:
                                        pass
                                    break
                            if capped_now:
                                thinking_capped = True
                                reasoning_only = True
                                if display.thinking_enabled():
                                    display._write(
                                        display.dim(
                                            f"\n[thinking reached {_cap_reason or f'{cap_budget} token cap'} — forcing convergence]"
                                        )
                                    )
                                # Abort the stream. The kernel re-injects the
                                # accumulated thinking as a user message with a
                                # convergence directive, so the reasoning is
                                # segmented, not lost.
                                break
                    elif event["type"] == "thinking_start":
                        if not thinking_cleared:
                            display.thinking_done()
                            thinking_cleared = True
                        if display.thinking_enabled():
                            display._write(display.dim("💭 thinking...\n"))
                    elif event["type"] == "block_stop":
                        if thinking_text and display.thinking_enabled():
                            display._write(display.dim("\n"))
                    elif event["type"] == "signature":
                        thinking_signature += event["content"]
                    elif event["type"] == "usage":
                        usage = {
                            "input_tokens": event.get("input_tokens"),
                            "output_tokens": event.get("output_tokens"),
                            "cache_read_input_tokens": event.get("cache_read_input_tokens"),
                            "cache_creation_input_tokens": event.get("cache_creation_input_tokens"),
                        }
                    elif event["type"] == "done":
                        break
                if thinking_capped:
                    # Release the underlying HTTP stream promptly instead of
                    # waiting for GC (we abandoned the generator mid-iteration).
                    try:
                        stream.close()
                    except Exception:
                        pass
                break
            except KeyboardInterrupt:
                if not thinking_cleared:
                    display.thinking_clear()
                raise
            except Exception as e:
                if not thinking_cleared:
                    display.thinking_clear()
                    thinking_cleared = True
                # ── Interrupted mid-stream: RETRY, then report honestly ──
                # The retry below used to be skipped as soon as ANY content had
                # arrived (`if content_parts or tool_calls: break`), and the
                # partial answer was accepted as the step's result. Two
                # consequences, both visible in the log as the row
                #   [04:09:57] | ✓ | 136.3s | ↑0 ↓0
                # (a) an unstable endpoint that drops the connection after the
                #     first token was never retried, so the turn carried on with
                #     half an answer; (b) the provider's usage chunk rides the
                #     TAIL of a COMPLETED stream (openai_provider.py:219,
                #     anthropic_provider.py:1059), so a broken stream yields no
                #     usage at all and the row advertised "0 tokens" as if the
                #     step had been free. Retry it like any other interruption:
                #     the regenerated answer REPLACES the partial text (history
                #     never holds both), and the text already printed is
                #     labelled as abandoned — disclosed, never silently
                #     duplicated.
                from flagscale_agent.react.retry import _extract_status
                _status = _extract_status(e)
                if _status == 400:
                    # Non-retryable 400 (e.g. tool_use/tool_result pairing):
                    # a permanent request error, not a transport hiccup.
                    raise
                if _stream_attempt < max_stream_retries:
                    wait = 2 ** _stream_attempt
                    if content_parts or tool_calls:
                        display.warn(
                            f"Stream broke mid-answer after "
                            f"{sum(len(p) for p in content_parts)} chars / "
                            f"{len(tool_calls)} tool call(s) "
                            f"({type(e).__name__}: {e}) — retrying in {wait}s. "
                            "The partial output above is ABANDONED and will be "
                            "regenerated; none of it is kept.")
                        # Reset the per-attempt accumulators, so the retry's
                        # output is the ONLY content returned. Without this the
                        # half-sentence would be glued onto the regenerated
                        # answer and land in history as one broken message.
                        content_parts.clear()
                        tool_calls.clear()
                        thinking_text = ""
                        thinking_signature = ""
                        streaming_started = False
                        streaming_trailing_newlines = 0
                        sentinel_stripper = display.SentinelStripper()
                    else:
                        display.warn(f"Stream interrupted, retrying in {wait}s...")
                    time.sleep(wait)
                    # A fresh stream is a fresh wall-clock window: carrying the
                    # dead attempt's elapsed time forward would let the
                    # in-stream cap abort a healthy retry.
                    _stream_t0 = time.time()
                    # Rebuild with the SAME call shape. Dropping force_tool here
                    # silently removed the channel constraint on every retried
                    # stream -- the same failure family as the 2-arg lambda in
                    # kernel.py (flag set, request still prose-only).
                    # A 2-arg test double still degrades rather than crashing.
                    if force_tool:
                        try:
                            stream = retry_with_backoff(
                                lambda: self.provider.chat_stream(
                                    messages, schemas, force_tool=True),
                                max_retries=3,
                            )
                        except TypeError:
                            stream = retry_with_backoff(
                                lambda: self.provider.chat_stream(
                                    messages, schemas),
                                max_retries=3,
                            )
                    else:
                        stream = retry_with_backoff(
                            lambda: self.provider.chat_stream(messages, schemas),
                            max_retries=3,
                        )
                    continue
                # Retries exhausted. Keep whatever arrived (dropping a real
                # partial answer would throw away work the user already paid
                # for), but flag the response as truncated so the caller
                # reports the step as INTERRUPTED — usage unknown — instead of
                # a green ✓ with the fabricated "↑0 ↓0" this fix exists for.
                if content_parts or tool_calls:
                    display.warn(
                        f"Stream still failing after {max_stream_retries + 1} "
                        f"attempts ({type(e).__name__}: {e}) — giving up; the "
                        "partial answer above is being used and the step is "
                        "reported as interrupted.")
                    stream_truncated = True
                    break
                raise

        # a sentinel, e.g. from a truncated stream) — it is genuine text.
        residual = sentinel_stripper.flush()
        if residual:
            residual, streaming_trailing_newlines = compress_newlines(
                residual, streaming_trailing_newlines, not streaming_started)
            if residual:
                streaming_started = True
                display._write(display.blue(residual) if display._use_color() else residual)

        if content_parts:
            if streaming_trailing_newlines > 1 and display._use_color():
                up = streaming_trailing_newlines - 1
                display._write(f"\033[{up}A\033[J")
                print()
            elif streaming_trailing_newlines == 0:
                print()

        # Stop the silence watchdog: the stream is finished, so it must not
        # close anything later. If it already tripped, honour the abort with
        # the same "capped" semantics as the token cap — the kernel reinjects
        # the accumulated reasoning with a convergence directive, so nothing
        # reasoned during that window is lost.
        _wd_done.set()
        if _silence_state["tripped_at"] is not None and not content_parts:
            thinking_capped = True
            reasoning_only = True

        parsed_tool_calls = None
        if tool_calls:
            parsed_tool_calls = []
            for tc in tool_calls:
                try:
                    arguments = json.loads(tc["arguments_json"]) if tc["arguments_json"] else {}
                except json.JSONDecodeError:
                    # Incomplete JSON from truncated stream - skip this tool call
                    continue
                parsed_tool_calls.append({"id": tc["id"], "name": tc["name"], "arguments": arguments})
            if not parsed_tool_calls:
                parsed_tool_calls = None

        return {"content": "".join(content_parts) or None, "tool_calls": parsed_tool_calls, "truncated": stream_truncated, "reasoning_only": reasoning_only, "thinking_capped": thinking_capped, "intra_degenerate": intra_degenerate, "thinking": thinking_text or None, "signature": thinking_signature or None}, usage

    # ── Tool execution (delegated to ToolExecutor) ──────────────────────────

    def _execute_tools(self, tool_calls):
        """Execute tools, intercepting evict/recall for special handling."""
        # Separate evict/recall from normal tools
        normal_calls = []
        special_results = {}  # index in tool_calls -> result string

        for i, tc in enumerate(tool_calls):
            if tc["name"] == "evict":
                special_results[i] = self.context_manager.handle_evict(tc.get("arguments", {}))
            elif tc["name"] == "recall":
                special_results[i] = self.context_manager.handle_recall(tc.get("arguments", {}))
            else:
                normal_calls.append((i, tc))

        # Execute normal tools
        if normal_calls:
            normal_tc_list = [tc for _, tc in normal_calls]
            try:
                normal_results = self._tool_executor.execute_batch(normal_tc_list)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                normal_results = [
                    f"Error executing tool: {e}\n\n[Tool: {tc['name']}]\n[Args: {tc.get('arguments', {})}]\n[Traceback]\n{tb}"
                    for tc in normal_tc_list
                ]
            for (orig_idx, _), result in zip(normal_calls, normal_results):
                special_results[orig_idx] = result

        # Reassemble in original order
        return [special_results[i] for i in range(len(tool_calls))]

    def _execute_tool(self, tool_call):
        return self._tool_executor.execute_single(tool_call)

    def _append_tool_results(self, tool_results: list[dict]):
        """Append tool results, merging them into a single user message.

        Anthropic API requires all tool_results for a batch of tool_uses
        to be in the SAME user message (immediately following the assistant message).
        """
        if not tool_results:
            return
        if len(tool_results) == 1:
            self.history.append(tool_results[0])
        else:
            # Merge all tool_result blocks into one user message
            merged_content = []
            for tr in tool_results:
                content = tr.get("content", [])
                if isinstance(content, list):
                    merged_content.extend(content)
                elif isinstance(content, str):
                    merged_content.append({"type": "text", "text": content})
            self.history.append({"role": "user", "content": merged_content})

    @staticmethod
    def _tool_display_summary(tool_name: str, arguments: dict) -> str:
        return tool_display_summary(tool_name, arguments)

    @staticmethod
    def _is_context_limit_error(e) -> bool:
        return _is_context_limit_error(e)

