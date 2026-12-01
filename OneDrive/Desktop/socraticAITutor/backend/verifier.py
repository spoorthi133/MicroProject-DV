"""STUB verifier.py - Builder 3 REPLACES THIS FILE. Same interface, fixed values.

error_type convention assumed by main.py: "unparseable" => "could not read the
step" (-> step_status "unclear", never counted as a mistake).
"""
import re
import sympy as sp


def solve_hidden(problem_text: str) -> dict:
    # fixed value matching the sample problem "5*x - 7 = 2*x + 8"
    return {"final_answer": ["x = 5"], "steps": ["3*x = 15", "x = 5"]}


def _solset(eq: str):
    lhs, rhs = eq.replace("^", "**").split("=", 1)
    x = sp.Symbol("x")
    return set(sp.solve(sp.sympify(lhs) - sp.sympify(rhs), x))


def check_step(previous: str, current: str) -> dict:
    try:
        same = _solset(previous) == _solset(current)
        done = bool(re.fullmatch(r"\s*x\s*=\s*-?[\d./]+\s*", current))
        return {"equivalent": same, "final_answer_reached": same and done,
                "error_type": None if same else "wrong_transformation"}
    except Exception:
        return {"equivalent": False, "final_answer_reached": False,
                "error_type": "unparseable"}
