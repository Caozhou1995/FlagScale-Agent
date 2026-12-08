"""Pin the 'undefined scale' clause: an agent must run its artifact on an input
LARGER than the example before delivering, and report peak memory + wall time.

Why this exists: video-processing trial SMZ2kC7 delivered a script that loaded
every frame into RAM (np.stack(...).astype(float32) + np.empty_like). The
example video is 120 frames (0.75 GB), the graded video is 330 frames (2.05 GB
x2). The agent's own robustness sweep varied brightness/noise/time-reversal but
never length, so it shipped a script the verifier SIGKILLed (returncode -9).
Reproduced here in a --memory=2g container: EXIT=137. The gap is not domain
knowledge — it is that the task text bounds SHAPE (dimensions/scale) but never
LENGTH, and the example's length silently stood in for the population's.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC


def test_scale_clause_present():
    low = SYSTEM_PROMPT_STATIC
    assert "3x the example's count or pixel size" in low, (
        "prompt must state the executable step: run the artifact on an input 3x "
        "the example's size before delivering"
    )
    assert "report peak memory and wall time" in low, (
        "the enlarged run must measure peak memory and wall time — a bigger input "
        "that is only eyeballed does not catch an OOM/SIGKILL"
    )


def test_scale_clause_attached_to_stream_or_bound_rule():
    """The new action must live in the same sentence as the bound-or-stream rule,
    so it is read as the concrete way to enforce it, not as a stray motto."""
    m = re.search(r"Bound it \(worst-case size[^.]*\.([^.]*\.)", SYSTEM_PROMPT_STATIC)
    assert m, "bound-or-stream rule missing from prompt"
    tail = m.group(1)
    assert "3x the example's count or pixel size" in tail, (
        "the 3x action must follow the bound-or-stream rule in the same sentence"
    )


def test_scale_clause_names_the_undefined_quantity():
    """A bare '3x' is ambiguous; the clause must name WHAT is scaled (count /
    pixel size) — the axis the task text failed to state."""
    assert "count or pixel size" in SYSTEM_PROMPT_STATIC, (
        "clause must name the axis that is undefined (element count or pixel size)"
    )
