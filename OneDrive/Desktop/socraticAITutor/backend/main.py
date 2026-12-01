"""main.py - FastAPI app: /health, /api/extract, /api/primer, /api/hint (Builder 2).

Run:  uvicorn main:app --reload --port 8000     (from backend/)

Security rule: the hidden solution (final answer / steps) lives only in the
server-side _hidden dict and in the LLM prompt. It is never returned, and
never logged. Only counts, levels and provider names are logged.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field, field_validator, model_validator  # noqa: E402

import guard  # noqa: E402  (Builder 3)
import hint_logic  # noqa: E402
import prompts  # noqa: E402
import verifier  # noqa: E402  (Builder 3)
from llm import LLMError, callLLM  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("tutor.main")

app = FastAPI(title="Socratic Class 10 Maths Tutor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TOPICS = ("linear_equations", "quadratic_equations", "arithmetic_progression", "other")
TOPIC_TITLES = {
    "linear_equations": "Linear Equations",
    "quadratic_equations": "Quadratic Equations",
    "arithmetic_progression": "Arithmetic Progressions",
}
STUCK_SECONDS = {"easy": 120, "medium": 240, "hard": 360}
IMAGE_TRIGGERS = {"manual", "stuck"}   # save Gemini quota: no board image on step_submitted
MAX_IMAGE_B64 = 8_000_000
VALID_STATUS = {"correct", "incorrect", "unclear", "none"}
UNREADABLE = {"unparseable", "parse_error", "unreadable"}


# =========================================================================
# Models
# =========================================================================
class Problem(BaseModel):
    id: str
    text: str
    topic: Literal["linear_equations", "quadratic_equations",
                   "arithmetic_progression", "other"] = "other"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    stuck_seconds: int = 0
    uncertain: Optional[bool] = None

    @field_validator("topic", mode="before")
    @classmethod
    def _topic(cls, v: Any) -> str:
        return v if v in TOPICS else "other"

    @field_validator("difficulty", mode="before")
    @classmethod
    def _diff(cls, v: Any) -> str:
        return v if v in STUCK_SECONDS else "medium"

    @model_validator(mode="after")
    def _stuck(self) -> "Problem":
        if self.stuck_seconds not in STUCK_SECONDS.values():
            self.stuck_seconds = STUCK_SECONDS[self.difficulty]
        return self


class ExtractIn(BaseModel):
    image_b64: str
    mime_type: str = "image/png"


class ExtractOut(BaseModel):
    problems: list[Problem]


class PrimerExample(BaseModel):
    problem: str
    steps: list[str]
    answer: str


class PrimerOut(BaseModel):
    title: str
    key_points: list[str]
    formulas: list[str]
    worked_example: PrimerExample


class HistoryItem(BaseModel):
    role: str
    content: str


class HintIn(BaseModel):
    session_id: str
    problem_id: str
    problem_text: str
    topic: str = "other"
    difficulty: str = "medium"
    step_id: str
    trigger: Literal["manual", "stuck", "step_submitted"]
    board_image_b64: Optional[str] = None
    board_text: str = ""
    previous_steps: list[str] = Field(default_factory=list)
    history: list[HistoryItem] = Field(default_factory=list)
    # Testing only; honoured when env ALLOW_DEBUG_FORCE=1. Not part of the contract.
    debug_force_level: Optional[int] = Field(default=None, ge=0, le=4)


class HintOut(BaseModel):
    hint: str
    hint_level: int
    read_as: str
    step_status: Literal["correct", "incorrect", "unclear", "none"]
    step_id: str                                         # echoed back so the frontend can log events
    trigger: Literal["manual", "stuck", "step_submitted"]  # echoed back


# =========================================================================
# Hidden-answer cache (server only)
# =========================================================================
_hidden: dict[tuple[str, str], dict] = {}


def _hkey(problem_id: str, text: str) -> tuple[str, str]:
    # text hash included: ids like "p1" repeat across uploads, and OCR text can be edited
    return problem_id, hashlib.sha1(text.strip().encode()).hexdigest()[:12]


def get_hidden(problem_id: str, problem_text: str) -> dict:
    k = _hkey(problem_id, problem_text)
    if k in _hidden:
        return _hidden[k]
    try:
        h = verifier.solve_hidden(problem_text) or {}
    except Exception as e:  # noqa: BLE001
        log.warning("solve_hidden failed (%s)", type(e).__name__)
        return {}                      # don't cache failures
    _hidden[k] = h
    return h


def hidden_answers(h: dict) -> list[str]:
    fa = h.get("final_answer")
    if fa is None:
        return []
    items = fa if isinstance(fa, (list, tuple)) else [fa]
    return [str(a) for a in items if str(a).strip()]


# =========================================================================
# /health
# =========================================================================
@app.get("/health")
def health() -> dict:
    return {"ok": True,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "groq_configured": bool(os.getenv("GROQ_API_KEY"))}


# =========================================================================
# /api/extract
# =========================================================================
@app.post("/api/extract", response_model=ExtractOut, response_model_exclude_none=True)
def extract(req: ExtractIn) -> ExtractOut:
    if not (req.mime_type.startswith("image/") or req.mime_type == "application/pdf"):
        raise HTTPException(400, "mime_type must be an image/* type or application/pdf")
    if len(req.image_b64) > 20_000_000:
        raise HTTPException(413, "file too large")
    try:
        raw = callLLM(prompts.EXTRACTION_PROMPT,
                      ["Extract the homework problems from the attached file."],
                      json=True, image_b64=req.image_b64, mime_type=req.mime_type,
                      use_cache=True, vision_required=True)
    except LLMError:
        raise HTTPException(503, "Could not read the homework right now. Please try again.")

    items = raw.get("problems", []) if isinstance(raw, dict) else raw
    problems: list[Problem] = []
    seen: set[str] = set()
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            continue
        pid = str(item.get("id") or f"p{i + 1}")
        if pid in seen:
            pid = f"p{i + 1}"
        seen.add(pid)
        try:
            problems.append(Problem.model_validate({**item, "id": pid, "text": str(item["text"]).strip()}))
        except Exception:  # noqa: BLE001  skip one bad item, keep the rest
            log.warning("dropped malformed problem #%d", i + 1)

    for p in problems:                 # pre-solve so /api/hint is fast
        get_hidden(p.id, p.text)
    log.info("extract: %d problems", len(problems))
    return ExtractOut(problems=problems)


# =========================================================================
# /api/primer
# =========================================================================
_primers: dict[str, dict] = {}


@app.get("/api/primer", response_model=PrimerOut)
def primer(topic: str = Query(...)) -> dict:
    if topic not in TOPIC_TITLES:
        raise HTTPException(400, f"topic must be one of {list(TOPIC_TITLES)}")
    if topic in _primers:
        return _primers[topic]
    system = prompts.fill(prompts.PRIMER_PROMPT,
                          {"topic": topic, "topic_title": TOPIC_TITLES[topic]})
    try:
        raw = callLLM(system, [f"Write the primer for {TOPIC_TITLES[topic]}."],
                      json=True, use_cache=True)
        data = PrimerOut.model_validate(raw).model_dump()
    except LLMError:
        raise HTTPException(503, "Primer unavailable right now. Please try again.")
    except Exception:  # noqa: BLE001  model returned the wrong shape
        raise HTTPException(502, "Primer came back malformed. Please try again.")
    _primers[topic] = data             # cached forever (process lifetime)
    return data


# =========================================================================
# /api/hint
# =========================================================================
def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _newest_step(board_text: str, previous_steps: list[str]) -> Optional[str]:
    """Last equation-looking line on the board, unless it is already an accepted step."""
    lines = [l.strip() for l in (board_text or "").splitlines() if l.strip()]
    eq_lines = [l for l in lines if "=" in l]
    cand = (eq_lines or lines or [None])[-1]
    if cand is None or (previous_steps and _norm(cand) == _norm(previous_steps[-1])):
        return None
    return cand


def _run_check(prev: Optional[str], cur: Optional[str]) -> tuple[str, Optional[str], bool]:
    """-> (status, error_type, final_answer_reached) from the verifier."""
    if not prev or not cur:
        return "none", None, False
    try:
        res = verifier.check_step(prev, cur) or {}
    except Exception as e:  # noqa: BLE001
        log.warning("check_step failed (%s)", type(e).__name__)
        return "unclear", None, False
    et, eq = res.get("error_type"), res.get("equivalent")
    if eq is True:
        return "correct", None, bool(res.get("final_answer_reached"))
    if eq is False and et not in UNREADABLE:
        return "incorrect", et, False
    return "unclear", et, False


def _sympy_text(status: str, et: Optional[str], final: bool) -> str:
    if status == "correct":
        return ("The latest step is CORRECT."
                + (" The student appears to have reached the final answer." if final else ""))
    if status == "incorrect":
        return (f"The latest step is INCORRECT (error type: {et or 'unknown'}). "
                "Do not write the corrected line.")
    if status == "unclear":
        return "The checker could not read or verify the latest step."
    return "There is no new step to check."


def _history_text(history: list[HistoryItem]) -> str:
    out = []
    for h in history[-8:]:
        who = "Student" if h.role.lower() in ("user", "student") else "Tutor"
        out.append(f"{who}: {h.content.strip()[:500]}")
    return "\n".join(out) or "(none)"


@app.post("/api/hint", response_model=HintOut)
def hint(req: HintIn) -> HintOut:
    # a. hidden solution (server only)
    hidden = get_hidden(req.problem_id, req.problem_text)
    answers = hidden_answers(hidden)

    # b. verifier on the newest step (first step is compared with the problem itself)
    board_text = req.board_text[:2000]
    prev_steps = req.previous_steps[-12:]
    newest = _newest_step(board_text, prev_steps)
    prev = prev_steps[-1] if prev_steps else (req.problem_text if "=" in req.problem_text else None)
    status, error_type, final_reached = _run_check(prev, newest)

    # c. level
    level = hint_logic.decide_level(req.session_id, req.problem_id, req.step_id,
                                    req.trigger, status, error_type, newest)
    if os.getenv("ALLOW_DEBUG_FORCE") == "1" and req.debug_force_level is not None:
        level = req.debug_force_level

    # d. prompt
    use_image = bool(req.board_image_b64) and req.trigger in IMAGE_TRIGGERS \
        and len(req.board_image_b64) <= MAX_IMAGE_B64
    level_block = prompts.fill(prompts.LEVEL_BLOCKS[level], {"error_type": error_type or "unknown"})
    system = prompts.fill(prompts.MASTER_TUTOR_PROMPT, {
        "problem_text": req.problem_text,
        "topic": req.topic,
        "difficulty": req.difficulty,
        "trigger": req.trigger,
        "hint_level": level,
        "hidden_answer": "; ".join(answers) or "(unknown - never state a final result)",
        "previous_steps": " | ".join(prev_steps) or "(none)",
        "board_text": board_text or "(empty)",
        "sympy_result": _sympy_text(status, error_type, final_reached),
        "history": _history_text(req.history),
        "image_note": ("A screenshot of the whiteboard is attached; if it disagrees with "
                       "the typed board text, trust the image." if use_image
                       else "No board image attached; use the typed board text."),
        "level_block": level_block,
    })

    # e. generate + leak guard (guard regenerates up to 2x, then returns a canned line)
    captured: dict = {}

    def generate() -> str:
        out = callLLM(system, ["Respond to the student now."], json=True,
                      image_b64=req.board_image_b64 if use_image else None)
        captured.clear()
        captured.update(out if isinstance(out, dict) else {"hint": str(out)})
        return str(captured.get("hint", "")).strip()

    try:
        reply = guard.safe_reply(generate, answers)
    except LLMError:
        log.error("hint: all providers failed -> canned level-%d hint", level)
        reply = ""
    if not reply or guard.is_leak(reply, answers):      # belt and braces
        reply = hint_logic.canned_hint(level)

    # f. response
    read_as = str(captured.get("read_as") or newest or "")[:300]
    if answers and not final_reached and guard.is_leak(read_as, answers):
        read_as = "your latest line"
    model_status = captured.get("step_status")
    if status in ("correct", "incorrect"):
        out_status = status                              # verifier is ground truth
    elif model_status in VALID_STATUS:
        out_status = model_status
    else:
        out_status = status
    log.info("hint: trigger=%s level=%d status=%s image=%s", req.trigger, level, out_status, use_image)
    return HintOut(hint=reply, hint_level=level, read_as=read_as, step_status=out_status,
                   step_id=req.step_id, trigger=req.trigger)