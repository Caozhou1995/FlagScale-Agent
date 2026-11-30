import re
from flagscale_agent.react import prompt as P
S=P.SYSTEM_PROMPT_STATIC if not hasattr(P,'SYSTEM_PROMPT_STATIC') else P.SYSTEM_PROMPT_STATIC
NEW='Only a quoted rule excluding it or an observed byte satisfying it takes it off the list'
def test_exit_condition_present():
    assert NEW in S
def test_exit_condition_forbids_practice():
    i=S.index(NEW); tail=S[i:i+len(NEW)+120]
    assert 'practice, prevalence, confidence do not' in tail
def test_exit_budget():
    assert P.prompt_len() <= P.PROMPT_BUDGET
