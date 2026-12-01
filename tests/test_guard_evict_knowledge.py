"""Tests for PostEvictRecoveryGuard and KnowledgeSkillGuard."""

import pytest
from unittest.mock import MagicMock
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.guard.post_evict_recovery import PostEvictRecoveryGuard, EVICT_THRESHOLD
from flagscale_agent.react.guard.knowledge_skill import KnowledgeSkillGuard


def _make_ctx(tool_name=None, tool_result=None, assistant_text=None, tool_args=None):
    ctx = MagicMock(spec=GuardContext)
    ctx.tool_name = tool_name
    ctx.tool_result = tool_result
    ctx.tool_args = tool_args or {}
    ctx.assistant_text = assistant_text
    ctx.context_pressure = 0.5
    ctx.evictable_indexes = []
    return ctx


def _advance(guard, ctx):
    """Simulate one real tool cycle: check_pre decision, then (if the call was
    not blocked) check_post persists the counter. KnowledgeSkillGuard moved the
    count increment into check_post so a blocked/not-yet-run call never inflates
    the counters — tests that accumulate calls must therefore drive BOTH phases.
    Returns the check_pre verdict so callers can assert on it.
    """
    verdict = guard.check_pre(ctx)
    # Mirror the kernel: a blocked call carries the marker in its result and does
    # NOT advance the count. Here the ctx has no such marker, so a real executed
    # call advances via check_post.
    guard.check_post(ctx)
    return verdict


# ── PostEvictRecoveryGuard ──

class TestPostEvictRecoveryGuard:
    def test_no_reminder_without_eviction(self):
        guard = PostEvictRecoveryGuard()
        ctx = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx) is None

    def test_no_reminder_below_threshold(self):
        guard = PostEvictRecoveryGuard()
        # Evict 5 messages (below threshold of 10)
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 5 message(s), freed ~2000 tokens.")
        guard.check_post(ctx)
        
        # Next tool call should not trigger reminder
        ctx2 = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx2) is None

    def test_reminder_after_heavy_eviction(self):
        guard = PostEvictRecoveryGuard()
        # Evict 15 messages (above threshold)
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 15 message(s), freed ~5000 tokens.")
        guard.check_post(ctx)
        
        # Next non-recovery tool should trigger reminder
        ctx2 = _make_ctx(tool_name="shell")
        verdict = guard.check_pre(ctx2)
        assert verdict is not None
        assert "evicted" in verdict.message.lower()
        assert "plan_status" in verdict.message
        assert "recall_search" in verdict.message
        assert "recall(index=N)" in verdict.message
        # Ruling: the recovery chain must point at the dedicated recall
        # tools, never at grepping the conversation_full.json ledger directly.
        assert "conversation_full" not in verdict.message

    def test_no_reminder_for_recovery_tools(self):
        guard = PostEvictRecoveryGuard()
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 20 message(s), freed ~8000 tokens.")
        guard.check_post(ctx)
        
        # Recovery tools should not trigger reminder
        for tool in ["plan_status", "memory_read", "memory_list", "recall",
                     "recall_search"]:
            ctx2 = _make_ctx(tool_name=tool)
            assert guard.check_pre(ctx2) is None

    def test_recovery_clears_state(self):
        guard = PostEvictRecoveryGuard()
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 12 message(s), freed ~4000 tokens.")
        guard.check_post(ctx)
        
        # Do recovery
        ctx2 = _make_ctx(tool_name="plan_status", tool_result="Plan: ...")
        guard.check_post(ctx2)
        
        # Next tool should NOT trigger reminder (state cleared)
        ctx3 = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx3) is None

    def test_cumulative_eviction(self):
        guard = PostEvictRecoveryGuard()
        # Two small evictions that sum above threshold
        ctx1 = _make_ctx(tool_name="evict", tool_result="Evicted 6 message(s), freed ~2000 tokens.")
        guard.check_post(ctx1)
        ctx2 = _make_ctx(tool_name="evict", tool_result="Evicted 6 message(s), freed ~2000 tokens.")
        guard.check_post(ctx2)
        
        # Total = 12, above threshold
        ctx3 = _make_ctx(tool_name="shell")
        verdict = guard.check_pre(ctx3)
        assert verdict is not None

    def test_only_reminds_once(self):
        guard = PostEvictRecoveryGuard()
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 15 message(s), freed ~5000 tokens.")
        guard.check_post(ctx)
        
        # First non-recovery tool: reminder
        ctx2 = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx2) is not None
        
        # Second non-recovery tool: no reminder (already reminded)
        ctx3 = _make_ctx(tool_name="read_file")
        assert guard.check_pre(ctx3) is None

    def test_empty_tool_name_safe(self):
        guard = PostEvictRecoveryGuard()
        # Trigger recovery state
        ctx = _make_ctx(tool_name="evict", tool_result="Evicted 20 message(s), freed ~8000 tokens.")
        guard.check_post(ctx)
        
        # Pre-LLM check with empty tool_name should not trigger
        ctx2 = _make_ctx(tool_name="")
        assert guard.check_pre(ctx2) is None
        
        # None tool_name should also be safe
        ctx3 = _make_ctx(tool_name=None)
        assert guard.check_pre(ctx3) is None


# ── KnowledgeSkillGuard ──

class TestKnowledgeSkillGuard:
    def test_no_reminder_initially(self):
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx) is None

    def test_inject_after_threshold(self):
        guard = KnowledgeSkillGuard()
        # Make INJECT_THRESHOLD calls without knowledge loading
        for i in range(guard.INJECT_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)
        
        # The Nth call should trigger inject
        ctx = _make_ctx(tool_name="read_file")
        verdict = guard.check_pre(ctx)
        assert verdict is not None
        assert verdict.action == "inject"
        assert "knowledge" in verdict.message.lower()
        # Strengthened: the inject must demand a FALSIFIABLE self-check
        # (name PROBLEM CLASS + STANDARD METHOD), not a bare "I know this".
        low = verdict.message.lower()
        assert "problem class" in low
        assert "standard method" in low
        assert "falsifiable" in low

    def test_inject_after_threshold(self):
        guard = KnowledgeSkillGuard()
        # Make BLOCK_THRESHOLD calls
        for i in range(guard.BLOCK_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)

        # The BLOCK_THRESHOLD-th call injects the escalated reminder (no block).
        ctx = _make_ctx(tool_name="shell")
        verdict = guard.check_pre(ctx)
        assert verdict is not None
        assert verdict.action == "inject"
        assert verdict.reason == "no_knowledge_load_80_calls"
        assert "exemption" in verdict.message.lower()
        # Strengthened: proceeding without research must be FALSIFIABLE — name
        # PROBLEM CLASS + STANDARD METHOD, not a bare "solid prior experience".
        low = verdict.message.lower()
        assert "problem class" in low
        assert "standard method" in low
        assert "falsifiable" in low

    def test_load_knowledge_resets(self):
        guard = KnowledgeSkillGuard()
        # Accumulate some calls
        for i in range(guard.INJECT_THRESHOLD - 2):
            ctx = _make_ctx(tool_name="shell")
            guard.check_pre(ctx)
        
        # Load knowledge resets counter
        ctx = _make_ctx(tool_name="load_knowledge")
        guard.check_pre(ctx)
        
        # Now need another full threshold before reminder
        for i in range(guard.INJECT_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            assert guard.check_pre(ctx) is None

    def test_load_skill_resets(self):
        guard = KnowledgeSkillGuard()
        for i in range(guard.INJECT_THRESHOLD - 2):
            ctx = _make_ctx(tool_name="shell")
            guard.check_pre(ctx)
        
        ctx = _make_ctx(tool_name="load_skill")
        guard.check_pre(ctx)
        
        # Counter reset
        ctx = _make_ctx(tool_name="shell")
        assert guard.check_pre(ctx) is None

    def test_meta_tools_dont_count(self):
        guard = KnowledgeSkillGuard()
        # Only meta tools — should never trigger
        for i in range(50):
            ctx = _make_ctx(tool_name="memory_read")
            guard.check_pre(ctx)
        
        ctx = _make_ctx(tool_name="plan_status")
        assert guard.check_pre(ctx) is None

    def test_accept_override_with_reason(self):
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(tool_name="shell")
        # Should accept override with sufficient reason
        assert guard.accept_override("This task is simple file editing, no domain knowledge needed", ctx)
        # Counter should be reset after override
        assert guard._calls_since_knowledge == 0

    def test_reject_override_without_reason(self):
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(tool_name="shell")
        assert not guard.accept_override("", ctx)
        assert not guard.accept_override("ok", ctx)

    def test_reset_turn_does_nothing(self):
        guard = KnowledgeSkillGuard()
        # Accumulate calls
        for i in range(5):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)
        assert guard._calls_since_knowledge == 5
        
        # reset_turn should NOT reset the counter
        guard.reset_turn()
        assert guard._calls_since_knowledge == 5

    def test_web_fetch_resets(self):
        """web_fetch fills an external knowledge gap → should reset counter."""
        guard = KnowledgeSkillGuard()
        for i in range(guard.INJECT_THRESHOLD - 2):
            ctx = _make_ctx(tool_name="shell")
            guard.check_pre(ctx)

        # web_fetch resets counter
        ctx = _make_ctx(tool_name="web_fetch")
        assert guard.check_pre(ctx) is None
        assert guard._calls_since_knowledge == 0

        # Fresh threshold needed before next reminder
        for i in range(guard.INJECT_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            assert guard.check_pre(ctx) is None

    def test_inject_mentions_web_fetch_and_external(self):
        """Inject text must point at BOTH internal and external channels."""
        guard = KnowledgeSkillGuard()
        for i in range(guard.INJECT_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)
        ctx = _make_ctx(tool_name="shell")
        verdict = guard.check_pre(ctx)
        assert verdict is not None and verdict.action == "inject"
        msg = verdict.message.lower()
        assert "web_fetch" in msg
        assert "external" in msg
        # no-alternative claim is flagged as a knowledge gap
        assert "no other method" in msg or "knowledge gap" in msg
        # INTERNAL/EXTERNAL labels are product-neutral (no brand qualifier)
        assert "internal domain" in msg
        assert "flagscale" not in msg

    def test_block_mentions_web_fetch_and_no_alternative(self):
        """Block text must cover web_fetch and the no-alternative-claim trap."""
        guard = KnowledgeSkillGuard()
        for i in range(guard.BLOCK_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)
        ctx = _make_ctx(tool_name="shell")
        verdict = guard.check_pre(ctx)
        assert verdict is not None and verdict.action == "inject"
        msg = verdict.message.lower()
        assert "web_fetch" in msg
        assert "no better" in msg or "no other method" in msg

    def test_block_internal_external_wording_symmetric(self):
        """INTERNAL/EXTERNAL domain labels must stay product-neutral and symmetric.

        The mechanism text describes the knowledge channel, not its contents, so
        neither label should carry a product/brand qualifier (e.g. "FlagScale").
        """
        guard = KnowledgeSkillGuard()
        for i in range(guard.BLOCK_THRESHOLD - 1):
            ctx = _make_ctx(tool_name="shell")
            _advance(guard, ctx)
        verdict = guard.check_pre(_make_ctx(tool_name="shell"))
        assert verdict is not None and verdict.action == "inject"
        assert "INTERNAL domains" in verdict.message
        assert "EXTERNAL domains" in verdict.message
        assert "FlagScale" not in verdict.message



# ── KnowledgeSkillGuard information-gain inject (check_post) ──

class TestKnowledgeSkillGuardInfoGainInject:
    """check_post now returns inject (not block) for knowledge tools — aligns with
    system prompt's Information Gain section. Inject is advisory, not blocking."""

    def test_inject_when_web_fetch_succeeds(self):
        """Successful web_fetch gets info-gain inject (was None when gate disabled)."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="web_fetch",
            tool_result="Here is the documentation page content..."
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"
        assert verdict.category == "knowledge_skill"

    def test_inject_on_web_fetch_network_error(self):
        """Network error gets info-gain inject with fallback guidance."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="web_fetch",
            tool_result="[WEB_FETCH_NETWORK_ERROR] Could not retrieve https://example.com: ConnectionError"
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"
        assert verdict.category == "knowledge_skill"

    def test_inject_case_insensitive_marker(self):
        """Network error marker triggers inject regardless of case."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="web_fetch",
            tool_result="[web_fetch_network_error] timeout"
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"

    def test_no_inject_for_non_network_web_fetch_errors(self):
        """Non-network errors (blocked, size exceeded) still get info-gain inject
        (they are knowledge tools returning a result)."""
        guard = KnowledgeSkillGuard()
        ctx1 = _make_ctx(
            tool_name="web_fetch",
            tool_result="[WEB_FETCH_BLOCKED] Blocked host: localhost"
        )
        v1 = guard.check_post(ctx1)
        assert v1 is not None
        assert v1.action == "inject"

        ctx2 = _make_ctx(
            tool_name="web_fetch",
            tool_result="[WEB_FETCH_SIZE_EXCEEDED] Response exceeded 5 MB limit..."
        )
        v2 = guard.check_post(ctx2)
        assert v2 is not None
        assert v2.action == "inject"

        ctx3 = _make_ctx(
            tool_name="web_fetch",
            tool_result="[WEB_FETCH_LOW_CONTENT] returned only 12 chars"
        )
        v3 = guard.check_post(ctx3)
        assert v3 is not None
        assert v3.action == "inject"

    def test_fetch_failures_route_to_switch_source_branch(self):
        """Every `[WEB_FETCH_*]` marker that means NO page was retrieved must
        take the failure branch — not only NETWORK_ERROR. A proxy refusal is the
        commonest failure on a filtered egress and used to be classified as a
        successful fetch (so the agent was told to 'classify what you now have'
        with nothing in hand, and answered from memory)."""
        guard = KnowledgeSkillGuard()
        failures = [
            "[WEB_FETCH_PROXY_REFUSED] Could not retrieve https://www.neb.com/x",
            "[WEB_FETCH_NETWORK_ERROR] ConnectionError",
            "[WEB_FETCH_UPSTREAM_502] bad gateway",
            "[WEB_FETCH_HTTP_403] forbidden",
            "[WEB_FETCH_BLOCKED] Blocked host: localhost",
        ]
        for result in failures:
            verdict = guard.check_post(
                _make_ctx(tool_name="web_fetch", tool_result=result))
            assert verdict is not None, result
            assert verdict.reason == "web_fetch_failure_switch_source", result
            msg = verdict.message
            # The three ordered escapes must be present, and memory-as-answer
            # must be explicitly refused.
            assert "SWITCH SOURCE" in msg
            assert "BYPASS THE HOP" in msg
            assert "OFFLINE SOURCE" in msg
            assert "NOT VERIFIED does NOT satisfy this" in msg

    def test_proxy_failure_is_not_evidence_about_the_host(self):
        """A script that never disabled the env proxy only proves something about
        the SCRIPT (measured 2026-12: a trial ran its own urllib fetcher through
        the env proxy, got CONNECT 500, wrote 'The proxy blocks neb.com entirely
        ... NEB is unreachable via proxy', installed an offline substitute and
        shipped without the element — while the guard text right above it already
        carried the working trust_env=False form with its 200 measurement. The
        wording stated the recipe but never named the attribution error, so the
        trial's own failed probe outranked it.)"""
        guard = KnowledgeSkillGuard()
        verdict = guard.check_post(
            _make_ctx(tool_name="web_fetch",
                      tool_result="[WEB_FETCH_PROXY_REFUSED] CONNECT 500"))
        msg = verdict.message
        assert "ATTRIBUTION" in msg
        assert "evidence about YOUR SCRIPT, not about the host" in msg
        assert "trust_env=False form ONCE" in msg

    def test_substitute_must_enumerate_covered_subrequirements(self):
        """A substitute source covers only the SUB-REQUIREMENTS it actually
        states. Measured on the DNA/BsaI task (2026-07, 6 clean trials): every
        run reached NEB's "add a base 5' of the recognition site" fact, found
        neb.com unreachable, switched to a mirror that did NOT carry that
        dimension, and treated the switch as closing the gap — then shipped
        primers with the site at index 0 and failed `assert i >= 1`. The old
        text licensed exactly that ("A different source that answers the gap
        fully substitutes"), so silence in the mirror read as permission."""
        guard = KnowledgeSkillGuard()
        verdict = guard.check_post(
            _make_ctx(tool_name="web_fetch",
                      tool_result="[WEB_FETCH_HTTP_403] forbidden"))
        msg = verdict.message
        assert "SUB-REQUIREMENTS" in msg
        assert "mark each ONE as covered" in msg
        assert "still open" in msg
        assert "not a finding" in msg
        # The superseded licence must be gone from the bytes.
        assert "fully substitutes" not in msg

    def test_degraded_but_acquired_fetches_stay_on_success_branch(self):
        """SIZE_EXCEEDED / LOW_CONTENT / UNSUPPORTED mean the body WAS
        retrieved — routing them to 'switch source' would push the agent to
        re-fetch content it already holds."""
        guard = KnowledgeSkillGuard()
        for result in ("[WEB_FETCH_SIZE_EXCEEDED] truncated ...",
                       "[WEB_FETCH_LOW_CONTENT] only nav",
                       "[WEB_FETCH_UNSUPPORTED] content-type application/pdf"):
            verdict = guard.check_post(
                _make_ctx(tool_name="web_fetch", tool_result=result))
            assert verdict is not None, result
            assert verdict.reason == "knowledge_info_gain_three_state", result

    def test_success_branch_no_longer_licenses_memory_substitution(self):
        """The success branch must not invite 'keep climbing on your best proxy
        and record which proxy you chose' — that was a written licence to answer
        from memory, contradicting SPEC-LOYALTY in the same message."""
        guard = KnowledgeSkillGuard()
        verdict = guard.check_post(_make_ctx(
            tool_name="web_fetch",
            tool_result="Golden Gate assembly uses BsaI-HF v2 ..."))
        assert verdict is not None
        assert "keep climbing on your best proxy" not in verdict.message

    def test_fetched_body_mentioning_a_marker_is_not_a_failure(self):
        """A successfully fetched page may quote a marker mid-text; only the
        START of the result decides, so that page must stay on the success
        branch."""
        guard = KnowledgeSkillGuard()
        body = ("Golden Gate assembly notes\n"
                "[WEB_FETCH_NETWORK_ERROR] is a marker this tool emits.\n"
                "BsaI-HF v2 requires GGTCTC(1/5).")
        verdict = guard.check_post(
            _make_ctx(tool_name="web_fetch", tool_result=body))
        assert verdict is not None
        assert verdict.reason == "knowledge_info_gain_three_state"

    def test_every_marker_web_fetch_emits_is_classified(self):
        """Guard against the original defect class: a guard that knows only ONE
        of the markers a tool actually emits. Enumerate the marker family from
        web_fetch.py's own source and require a classification for each, so a
        marker added later cannot silently fall into the success branch.

        Plain string scanning, not a regex — marker detection must never depend
        on pattern matching in this codebase.
        """
        import inspect
        from flagscale_agent.react.tools import web_fetch as _wf

        src = inspect.getsource(_wf)
        emitted = set()
        rest = src
        prefix = "[WEB_FETCH_"
        while prefix in rest:
            _, rest = rest.split(prefix, 1)
            name = ""
            for ch in rest:
                if ch.isalpha() or ch == "_":
                    name += ch
                else:
                    break
            if name:
                emitted.add(prefix + name)
        # the two template markers carry an HTTP status suffix
        emitted = {("[WEB_FETCH_HTTP_403" if m == "[WEB_FETCH_HTTP_"
                    else "[WEB_FETCH_UPSTREAM_502" if m == "[WEB_FETCH_UPSTREAM_"
                    else m) for m in emitted}
        assert len(emitted) >= 8, emitted  # the family really was enumerated
        # Which side a marker belongs on is decided by its own claim, not by a
        # list: the PDF family says the file WAS downloaded and only its text
        # layer failed, which is a degraded reading rather than "nothing came
        # back". A hardcoded side list would file every future marker as a
        # failure by default — the defect this guard exists to prevent.
        # Explicitly name BOTH sides. Deriving the expectation from the same
        # constant the code uses would be a check that cannot fail — these
        # markers are the ones whose real messages say "the bytes arrived".
        MUST_BE_ACQUIRED = (
            "[WEB_FETCH_SIZE_EXCEEDED", "[WEB_FETCH_LOW_CONTENT",
            "[WEB_FETCH_UNSUPPORTED", "[WEB_FETCH_TRUNCATED",
            "[WEB_FETCH_PDF_UNDECODED",
            "[WEB_FETCH_PDF_NO_TEXT", "[WEB_FETCH_PDF_UNDECODABLE",
        )
        MUST_BE_FAILURE = (
            "[WEB_FETCH_HTTP_403", "[WEB_FETCH_HTTP_404",
            "[WEB_FETCH_NETWORK_ERROR", "[WEB_FETCH_PROXY_REFUSED",
            "[WEB_FETCH_BLOCKED", "[WEB_FETCH_UPSTREAM_502",
        )
        # The two sides must be disjoint and cover the enumerated family.
        assert not set(MUST_BE_ACQUIRED) & set(MUST_BE_FAILURE)
        assert set(emitted) <= set(MUST_BE_ACQUIRED) | set(MUST_BE_FAILURE), (
            "a marker exists that this test does not classify", 
            set(emitted) - (set(MUST_BE_ACQUIRED) | set(MUST_BE_FAILURE)))
        for marker in sorted(emitted):
            verdict = KnowledgeSkillGuard().check_post(
                _make_ctx(tool_name="web_fetch", tool_result=f"{marker}] x"))
            assert verdict is not None, marker
            expected = ("knowledge_info_gain_three_state"
                        if marker in MUST_BE_ACQUIRED
                        else "web_fetch_failure_switch_source")
            assert verdict.reason == expected, (marker, verdict.reason)

    def test_no_inject_for_non_knowledge_tools(self):
        """Info-gain inject only fires for knowledge tools, not shell/etc."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="shell",
            tool_result="curl: (7) Failed to connect"
        )
        assert guard.check_post(ctx) is None

    def test_no_inject_when_tool_result_none(self):
        """Guard handles missing tool_result gracefully."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(tool_name="web_fetch", tool_result=None)
        assert guard.check_post(ctx) is None

    def test_inject_for_load_knowledge(self):
        """load_knowledge also gets info-gain inject."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="load_knowledge",
            tool_result="NCCL topology detection algorithm..."
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"

    def test_inject_for_load_skill(self):
        """load_skill also gets info-gain inject."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="load_skill",
            tool_result="Skill content: train-run workflow..."
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"

    def test_success_inject_presents_three_state_loop(self):
        """Successful fetch inject presents the acquired/missing/self-fillable
        three-state loop so the agent knows its next move."""
        guard = KnowledgeSkillGuard()
        ctx = _make_ctx(
            tool_name="web_fetch",
            tool_result="Here is the documentation page content..."
        )
        verdict = guard.check_post(ctx)
        assert verdict is not None
        assert verdict.action == "inject"
        msg = verdict.message.upper()
        # All three states must be named
        assert "ACQUIRED" in msg
        assert "MISSING" in msg
        assert "SELF-FILLABLE" in msg
        assert verdict.reason == "knowledge_info_gain_three_state"
