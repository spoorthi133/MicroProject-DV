"""API tests (needs: pip install -r requirements.txt).  pytest -q test_api.py
Mocks the LLM, so no keys or network are needed."""
import os
os.environ["ALLOW_DEBUG_FORCE"] = "1"
from fastapi.testclient import TestClient
import main, llm, hint_logic

client = TestClient(main.app)
BASE = dict(session_id="s1", problem_id="p1", problem_text="5*x - 7 = 2*x + 8",
            topic="linear_equations", difficulty="easy", step_id="1",
            trigger="manual", board_text="5*x - 7 = 2*x + 8")

def fake_llm(replies):
    prompts_seen, it = [], iter(replies)
    def f(system, user_parts, **kw):
        prompts_seen.append(system); return {"hint": next(it), "read_as": "5x-7=2x+8", "step_status": "none"}
    main.callLLM = f
    return prompts_seen

def test_health():
    assert client.get("/health").json()["ok"] is True

def test_echoes_step_id_and_trigger():
    fake_llm(["What would you do first?"])
    r = client.post("/api/hint", json={**BASE, "step_id": "7", "trigger": "stuck"}).json()
    assert r["step_id"] == "7" and r["trigger"] == "stuck"

def test_levels_change_prompt():
    seen = fake_llm(["What would you do first?"] * 5)
    for lv in range(5):
        r = client.post("/api/hint", json={**BASE, "debug_force_level": lv}).json()
        assert r["hint_level"] == lv and f"LEVEL {lv}" in seen[lv]

def test_hidden_answer_never_in_response():
    fake_llm(["So x = 5.", "The answer is 5", "x equals 5", "x = 5"])   # leaks every time
    r = client.post("/api/hint", json=BASE).json()
    assert not main.guard.is_leak(r["hint"], ["x = 5"])
    assert "x = 5" not in str(r) and "answer is 5" not in str(r)

def test_primer_cached_and_bad_topic():
    n = {"c": 0}
    def f(*a, **k):
        n["c"] += 1
        return {"title": "T", "key_points": ["a"], "formulas": ["x"],
                "worked_example": {"problem": "p", "steps": ["s"], "answer": "a"}}
    main.callLLM = f
    assert client.get("/api/primer", params={"topic": "linear_equations"}).status_code == 200
    client.get("/api/primer", params={"topic": "linear_equations"})
    assert n["c"] == 1
    assert client.get("/api/primer", params={"topic": "calculus"}).status_code == 400

def test_extract_fills_stuck_seconds():
    main.callLLM = lambda *a, **k: {"problems": [
        {"id": "p1", "text": "Solve 5*x - 7 = 2*x + 8", "topic": "linear_equations", "difficulty": "hard"},
        {"text": "x**2 - 5*x + 6 = 0", "topic": "weird"}]}
    r = client.post("/api/extract", json={"image_b64": "AAAA", "mime_type": "image/png"}).json()
    assert [p["stuck_seconds"] for p in r["problems"]] == [360, 240]
    assert r["problems"][1]["topic"] == "other"