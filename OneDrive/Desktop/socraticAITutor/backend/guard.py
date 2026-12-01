"""STUB guard.py - Builder 3 REPLACES THIS FILE. Same interface.

hidden_answer is a list[str] (a plain str is also accepted).
"""
import re

FALLBACK = "Let's slow down. Tell me what you think the next small step is, and why."


def _values(answers):
    if isinstance(answers, str):
        answers = [answers]
    vals = set()
    for a in answers or []:
        a = str(a).strip()
        if a:
            vals.add(a)
            vals.add(a.split("=")[-1].strip())
    # whitespace-flexible: "x = 5" also matches "x=5"
    return [re.escape(v).replace(r"\ ", r"\s*") for v in vals if v]


# not followed by another digit or a decimal part ("5." at end of sentence still counts)
_END = r"(?!\d|\.\d)"


def is_leak(reply_text: str, hidden_answer) -> bool:
    for v in _values(hidden_answer):
        if re.search(rf"(?:^|[^\w.]){v}{_END}", reply_text, re.I) and "=" in v:
            return True                       # full form: "x = 5", "x=5."
        if re.search(rf"(?:=|\bis\b|\bequals\b|\banswer\b[^.\n]{{0,15}}?)\s*{v}{_END}",
                     reply_text, re.I):
            return True                       # "= 5", "is 5", "the answer is 5."
    return False


def safe_reply(generate_fn, hidden_answer, max_regen: int = 2) -> str:
    for _ in range(max_regen + 1):
        reply = generate_fn()
        if not is_leak(reply, hidden_answer):
            return reply
    return FALLBACK