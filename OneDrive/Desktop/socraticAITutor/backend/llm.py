"""llm.py - callLLM wrapper (Builder 2).

Gemini (google-genai) first -> one retry on 429/5xx/timeout -> Groq fallback
(text only). Logs which provider answered. NEVER logs prompts or replies.

Env: GEMINI_API_KEY, GEMINI_MODEL (e.g. a flash model), GROQ_API_KEY,
     GROQ_MODEL (default llama-3.3-70b-versatile),
     LLM_DISABLE_GEMINI=1  (testing: force the Groq path)
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json as _json  # the public arg is called `json`, so alias the module
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

try:
    import httpx
except ImportError:  # keeps the module importable for offline tests
    httpx = None  # type: ignore

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

log = logging.getLogger("tutor.llm")

TIMEOUT_S = 20
RETRY_DELAY_S = 1.0
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
IMAGE_UNAVAILABLE_NOTE = (
    "\n\n[NOTE: the whiteboard image is unavailable in this reply. "
    "Rely only on the typed board text above.]"
)
JSON_SUFFIX = "\n\nRespond with a single valid JSON object and nothing else."

_cache: dict[str, Any] = {}
_cache_lock = threading.Lock()


class LLMError(RuntimeError):
    """All providers failed (or returned unusable output)."""


# ---------------------------------------------------------------- providers
_gemini_client = None


def _b64(data: str) -> str:
    """Accept raw base64 or a data: URL."""
    return data.split(",", 1)[1] if data.startswith("data:") else data


def _gemini_complete(system: str, user_text: str, json_mode: bool,
                     image_b64: str | None, mime_type: str) -> str:
    global _gemini_client
    from google import genai
    from google.genai import types

    if _gemini_client is None:
        _gemini_client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000),  # ms
        )
    contents: list[Any] = []
    if image_b64:
        contents.append(types.Part.from_bytes(
            data=base64.b64decode(_b64(image_b64)), mime_type=mime_type))
    contents.append(user_text)
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json" if json_mode else "text/plain",
        temperature=0.4,
    )
    resp = _gemini_client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=contents, config=cfg)
    text = resp.text
    if not text:
        raise LLMError("gemini returned empty text (blocked or no candidates)")
    return text


def _groq_complete(system: str, user_text: str, json_mode: bool) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY not set")
    if httpx is None:
        raise LLMError("httpx not installed")
    body: dict[str, Any] = {
        "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "messages": [
            {"role": "system", "content": system + (JSON_SUFFIX if json_mode else "")},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.4,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = httpx.post(GROQ_URL, json=body, timeout=TIMEOUT_S,
                   headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    if not text:
        raise LLMError("groq returned empty text")
    return text


# ---------------------------------------------------------------- retry logic
def _status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(exc, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def _is_retriable(exc: BaseException) -> bool:
    code = _status_code(exc)
    if code is not None:
        return code == 429 or code >= 500
    if httpx is not None and isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError)) or "timed out" in str(exc).lower()


def _attempt(fn: Callable[[], str], name: str) -> str:
    """Call fn; on a retriable error wait briefly and try exactly once more."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        if not _is_retriable(e):
            raise
        log.warning("%s transient error (%s %s), retrying once",
                    name, type(e).__name__, _status_code(e))
        time.sleep(RETRY_DELAY_S)
        return fn()


def _complete(system: str, user_text: str, json_mode: bool, image_b64: str | None,
              mime_type: str, vision_required: bool) -> tuple[str, str]:
    """-> (raw_text, provider). Raises LLMError if every provider fails."""
    if os.getenv("GEMINI_API_KEY") and os.getenv("LLM_DISABLE_GEMINI") != "1":
        try:
            return _attempt(lambda: _gemini_complete(
                system, user_text, json_mode, image_b64, mime_type), "gemini"), "gemini"
        except Exception as e:  # noqa: BLE001
            log.warning("gemini failed (%s %s) -> fallback",
                        type(e).__name__, _status_code(e))
    else:
        log.info("gemini not configured/disabled -> groq")

    if image_b64 and vision_required:
        raise LLMError("vision provider unavailable and this call needs the image")
    if image_b64:
        user_text += IMAGE_UNAVAILABLE_NOTE
    try:
        return _attempt(lambda: _groq_complete(system, user_text, json_mode), "groq"), "groq"
    except Exception as e:  # noqa: BLE001
        log.error("groq failed (%s %s)", type(e).__name__, _status_code(e))
        raise LLMError("all LLM providers failed") from None


# ---------------------------------------------------------------- JSON parsing
_FENCE_START = re.compile(r"^\s*```(?:json|JSON)?\s*")
_FENCE_END = re.compile(r"\s*```\s*$")
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')


def parse_json(text: str) -> Any:
    t = _FENCE_END.sub("", _FENCE_START.sub("", text.strip()))
    candidates = [t]
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    ends = [i for i in (t.rfind("}"), t.rfind("]")) if i != -1]
    if starts and ends and min(starts) < max(ends):
        candidates.append(t[min(starts): max(ends) + 1])
    for c in candidates:
        for variant in (c, _BAD_ESCAPE.sub(r"\\\\", c)):  # 2nd: repair stray LaTeX slashes
            try:
                return _json.loads(variant)
            except ValueError:
                continue
    raise ValueError("no valid JSON found")


# ---------------------------------------------------------------- public API
def callLLM(system: str, user_parts: str | list[str], json: bool = True,
            image_b64: str | None = None, *, mime_type: str = "image/png",
            use_cache: bool = False, vision_required: bool = False) -> dict | list | str:
    """Return parsed JSON (json=True) or text.

    image_b64       : optional image/PDF (Gemini only; Groq gets a note instead)
    use_cache       : in-memory memoisation (use for extract / primer)
    vision_required : if True and Gemini fails, raise instead of using Groq
    """
    user_text = user_parts if isinstance(user_parts, str) else "\n\n".join(user_parts)
    key = None
    if use_cache:
        img_h = hashlib.sha256(image_b64.encode()).hexdigest() if image_b64 else ""
        key = hashlib.sha256(
            "\x00".join([system, user_text, img_h, mime_type, str(json)]).encode()
        ).hexdigest()
        with _cache_lock:
            if key in _cache:
                log.info("provider=cache")
                return copy.deepcopy(_cache[key])

    t0 = time.time()
    text, provider = _complete(system, user_text, json, image_b64, mime_type, vision_required)
    result: Any = text
    if json:
        try:
            result = parse_json(text)
        except ValueError:
            log.warning("bad JSON from %s, retrying once", provider)
            text, provider = _complete(
                system, user_text + "\n\nYour previous reply was not valid JSON. "
                "Reply again with ONLY the JSON object.", True, image_b64,
                mime_type, vision_required)
            try:
                result = parse_json(text)
            except ValueError:
                raise LLMError("model did not return valid JSON") from None
    log.info("provider=%s ms=%d", provider, (time.time() - t0) * 1000)

    if key:
        with _cache_lock:
            _cache[key] = copy.deepcopy(result)
    return result


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
