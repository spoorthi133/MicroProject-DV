"""Offline tests (no network, no FastAPI needed):  python test_logic.py  or  pytest"""
import os, logging
os.environ.pop("GEMINI_API_KEY", None)
import llm, hint_logic, prompts, guard

class FakeHTTP(Exception):
    def __init__(self, code): self.code = code

def setup_function(_=None):
    hint_logic.reset_all(); llm.clear_cache()
    os.environ["GEMINI_API_KEY"] = "x"; os.environ["GROQ_API_KEY"] = "y"
    os.environ.pop("LLM_DISABLE_GEMINI", None)
    llm.RETRY_DELAY_S = 0

def test_fallback_to_groq_after_retry():
    calls = {"g": 0}
    def g(*a, **k): calls["g"] += 1; raise FakeHTTP(429)
    seen = {}
    def q(system, user, json_mode): seen["user"] = user; return '```json\n{"hint": "ok"}\n```'
    llm._gemini_complete, llm._groq_complete = g, q
    out = llm.callLLM("sys", ["board: x=1"], image_b64="AAAA")
    assert out == {"hint": "ok"}
    assert calls["g"] == 2                       # tried, retried once, then fell back
    assert "image is unavailable" in seen["user"]  # Groq told the image is missing

def test_non_retriable_error_goes_straight_to_groq():
    calls = {"g": 0}
    def g(*a, **k): calls["g"] += 1; raise FakeHTTP(400)
    llm._gemini_complete, llm._groq_complete = g, lambda s, u, j: '{"a": 1}'
    assert llm.callLLM("s", "u") == {"a": 1} and calls["g"] == 1

def test_json_retry_and_cache():
    n = {"c": 0}
    def g(*a, **k):
        n["c"] += 1
        return "not json" if n["c"] == 1 else '{"ok": true}'
    llm._gemini_complete = g
    assert llm.callLLM("s", "u", use_cache=True) == {"ok": True} and n["c"] == 2
    assert llm.callLLM("s", "u", use_cache=True) == {"ok": True} and n["c"] == 2  # cached

def test_vision_required_never_uses_groq():
    llm._gemini_complete = lambda *a, **k: (_ for _ in ()).throw(FakeHTTP(500))
    llm._groq_complete = lambda *a, **k: "{}"
    try: llm.callLLM("s", "u", image_b64="AAAA", vision_required=True); assert False
    except llm.LLMError: pass

def test_levels():
    d = lambda **k: hint_logic.decide_level("s", "p", "1", **{"step_status": "none", **k})
    assert d(trigger="step_submitted") == 0
    assert d(trigger="step_submitted", step_status="incorrect", error_type="sign", current_step="a") == 1
    assert d(trigger="manual", step_status="incorrect", error_type="sign", current_step="a") == 2   # tap, same step: not re-counted
    assert d(trigger="step_submitted", step_status="incorrect", error_type="sign", current_step="b") == 2  # repeat
    assert d(trigger="step_submitted", step_status="incorrect", error_type="arith", current_step="c") == 4  # 3rd mistake
    assert d(trigger="step_submitted", step_status="correct", current_step="d") == 0   # reset
    assert d(trigger="step_submitted") == 0
    assert d(trigger="stuck") == 3
    assert d(trigger="stuck") == 4              # still stuck at 3
    hint_logic.reset_all()
    assert [d(trigger="manual") for _ in range(5)] == [1, 2, 3, 4, 4]

def test_prompts_fill_and_blocks():
    out = prompts.fill(prompts.MASTER_TUTOR_PROMPT, {"level_block": prompts.LEVEL_BLOCKS[0]})
    assert "LEVEL 0" in out and '"step_status"' in out        # JSON braces survive
    assert len(prompts.LEVEL_BLOCKS) == 5
    assert all(f"LEVEL {i}" in b for i, b in enumerate(prompts.LEVEL_BLOCKS))

def test_stub_guard():
    assert guard.is_leak("So x = 5!", ["x = 5"]) and guard.is_leak("the answer is 5", ["x = 5"])
    assert not guard.is_leak("Subtract 2*x from both sides: 5*x - 2*x", ["x = 5"])
    assert guard.is_leak("So x = 5.", ["x = 5"]) and guard.is_leak("x=5", ["x = 5"])  # regression: trailing period
    assert guard.is_leak("It equals 5.", ["x = 5"]) and not guard.is_leak("try 5.2 next", ["x = 5"])
    seq = iter(["x = 5", "It equals 5", "What do you subtract first?"])
    assert guard.safe_reply(lambda: next(seq), ["x = 5"]) == "What do you subtract first?"
    assert guard.safe_reply(lambda: "x = 5", ["x = 5"]) == guard.FALLBACK

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            setup_function(); fn(); print("PASS", name)