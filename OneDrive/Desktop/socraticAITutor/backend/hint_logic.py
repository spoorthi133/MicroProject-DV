"""hint_logic.py - hint-level escalation + in-memory session state (Builder 2).

State is keyed by (session_id, problem_id, step_id) and is the ONLY owner of
hint-level state. Levels: 0 guide, 1 small hint, 2 specific, 3 break down,
4 concept + simpler example. Within a step the level never goes down; a correct
step drops the state so the next step starts at 0.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass

MAX_LEVEL = 4
MAX_STATES = 5000  # LRU cap so a long demo can't grow memory forever


@dataclass
class StepState:
    mistake_count: int = 0
    hint_level: int = 0
    hint_taps: int = 0
    last_error_type: str | None = None
    last_checked_step: str | None = None  # stops one wrong step being counted twice


_states: "OrderedDict[tuple[str, str, str], StepState]" = OrderedDict()
_lock = threading.Lock()

# Used when the LLM is down or the leak guard rejects everything. Never leaks.
CANNED_HINTS = {
    0: "Let's look at the problem together. What do you think the very first move should be?",
    1: "Good effort! Take another careful look at your last line. Does each term match the line before it?",
    2: "You're close. Re-check the exact operation you did to get that line, and try it again slowly.",
    3: "Let's break it down. Write only the very first small move, and tell me what you did to both sides.",
    4: "Let's try a simpler problem first, with smaller numbers, then use the same idea on yours. Which step feels shakiest?",
}


def canned_hint(level: int) -> str:
    return CANNED_HINTS[max(0, min(MAX_LEVEL, level))]


def decide_level(session_id: str, problem_id: str, step_id: str, trigger: str,
                 step_status: str = "none", error_type: str | None = None,
                 current_step: str | None = None) -> int:
    """Update state for this step and return the hint level to use (0-4).

    step_status : verifier verdict on the newest step: correct|incorrect|unclear|none
    current_step: text of that newest step (used to avoid double-counting a mistake
                  when the student taps "hint" again without changing the step)
    """
    key = (session_id, problem_id, step_id)
    with _lock:
        if step_status == "correct":          # step solved -> reset for the next one
            _states.pop(key, None)
            return 0

        st = _states.pop(key, None) or StepState()
        prev = st.hint_level
        level = prev                           # monotonic within a step

        if step_status == "incorrect":
            if current_step is None or current_step != st.last_checked_step:
                st.mistake_count += 1
                repeat = error_type is not None and error_type == st.last_error_type
                if st.mistake_count == 1:
                    level = max(level, 1)
                if repeat or st.mistake_count == 2:
                    level = max(level, 2)
                if st.mistake_count >= 3:
                    level = max(level, 4)
                st.last_error_type = error_type
                st.last_checked_step = current_step
            elif st.mistake_count:
                level = max(level, 1)

        if trigger == "stuck":
            level = MAX_LEVEL if prev >= 3 else max(level, 3)   # still stuck at 3 -> 4
        elif trigger == "manual":
            st.hint_taps += 1
            level = max(level, min(prev + 1, MAX_LEVEL))

        st.hint_level = min(level, MAX_LEVEL)
        _states[key] = st                      # re-insert = most recently used
        while len(_states) > MAX_STATES:
            _states.popitem(last=False)
        return st.hint_level


def get_state(session_id: str, problem_id: str, step_id: str) -> dict | None:
    """Server-side debugging only; never return this to the client."""
    with _lock:
        st = _states.get((session_id, problem_id, step_id))
        return asdict(st) if st else None


def reset_all() -> None:
    with _lock:
        _states.clear()
