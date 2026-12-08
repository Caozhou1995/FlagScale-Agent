"""Pin the 'resource ceiling' clause: the prompt must make the PHYSICAL ceiling
the fixed input and the ALGORITHM the free variable — not a sample multiplier.

Superseded wording (declared STALE ANCHOR): the earlier version of this file
pinned "3x the example's count or pixel size". The user rejected that reading:
scaling a sample by 3 is case-by-case tuning, not understanding the physics.
The clause now says the ceiling (memory / time / input size) is physical and
fixed, that complexity and peak occupancy must be stated at the LARGEST input
the task can hand you, and that busting the ceiling means changing the
algorithm (single pass, bounded window) — never shrinking the sample.

Field evidence (unchanged): video-processing trial delivered a script that
loaded every frame into RAM (np.stack(...).astype(float32) + np.empty_like).
Example = 120 frames (0.75 GB); graded = 330 frames (2.05 GB x2) -> cgroup
SIGKILL, returncode -9; reproduced in a --memory=2g container as EXIT=137.
The agent had already written "But for longer videos, stacking could be large"
and then dismissed it with "for a 10s video at 30fps that's fine" — thought
without a budget, which is what this clause now forces.
"""

import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC


def test_ceiling_is_physical_and_algorithm_is_the_free_variable():
    low = SYSTEM_PROMPT_STATIC
    assert "Resource ceilings are physical and fixed; the algorithm is the free variable" in low, (
        "prompt must state the physics: the ceiling is fixed, the algorithm is what adapts"
    )


def test_scale_requirement_is_largest_input_not_a_multiplier():
    low = SYSTEM_PROMPT_STATIC
    assert "LARGEST input the task can hand you" in low, (
        "the quantity must be the largest input the task can hand you — not a multiple of the example"
    )
    assert "never shrink the sample" in low, (
        "shrinking the sample to fit the ceiling is the exact failure this clause forbids"
    )


def test_ceiling_clause_attached_to_bound_or_stream_rule():
    """The clause must live in the same sentence as the bound-or-stream rule, so it
    reads as the concrete way to enforce that rule, not as a stray motto."""
    m = re.search(r"Bound it \(worst-case size.*?never shrink the sample\.", SYSTEM_PROMPT_STATIC, re.S)
    assert m, "bound-or-stream rule and its resource-ceiling elaboration missing from prompt"
    tail = m.group(0)
    assert "change the algorithm (single pass, bounded window)" in tail, (
        "the remedy must follow the bound-or-stream rule in the same clause"
    )


def test_ceiling_clause_names_the_cheapest_algorithmic_remedies():
    low = SYSTEM_PROMPT_STATIC
    for remedy in ("single pass", "bounded window"):
        assert remedy in low, f"clause must name the concrete remedy: {remedy}"
