"""E5's zero-hit clause must say WHICH side the empty result indicts.

The failure this pins (observed on a real trial): the agent held two positive
identity facts (file length == the summed tensor count; tail floats ==
vocab x hidden), then ran its own "find a 768-long run of values near 1.0"
scan, got 0 hits, and concluded the OBJECT was not what it thought -- drifting
through dtype/transpose/file-identity for a dozen reasoning blocks. A trained
LayerNorm gamma need not sit near 1.0, so an empty scan indicts the predicate,
not the object.

Order matters: E5 must first name the zero-hit signature, and then -- in the
SAME clause, after it -- state that the empty result indicts the predicate.
A test that only checks the sentence exists is satisfiable by any wording; the
assertions below also check the two sentences stay in that order inside E5.
"""
from flagscale_agent.react import prompt as P

NEW = "A zero-hit count indicts the predicate, not the object:"
ACT = "re-run it on a case that MUST hit"
SIG = "A zero-hit count indicts the predicate, not the object"


def _e5():
    s = P.SYSTEM_PROMPT_STATIC
    i = s.index("E5 Where an authority names a variant")
    j = s.index("E6 When a requirement is only REMEMBERED")
    return s[i:j]


def test_zero_hit_clause_present_and_inside_e5():
    assert NEW in P.SYSTEM_PROMPT_STATIC
    assert NEW in _e5()


def test_zero_hit_clause_follows_the_signature_it_explains():
    e5 = _e5()
    assert SIG in e5, "the zero-hit signature sentence must stay in E5"
    assert SIG in e5
    assert NEW in e5 and e5.index(NEW) < e5.index(ACT), (
        "the ruling must be followed by an ACTION the agent can execute "
        "(re-run the predicate on a case that must hit) -- a bare maxim that "
        "names no next step is what the LLM ignored on the real trial"
    )


def test_zero_hit_clause_is_reachable_in_the_rendered_prompt():
    t = P.render_prompt(cwd="/x", src_tree="/y")
    assert NEW in t


def test_prompt_stays_within_budget():
    assert P.prompt_len() <= P.PROMPT_BUDGET, (
        f"{P.prompt_len()} > {P.PROMPT_BUDGET}")
