"""#5 문장화 확인: LLM 성공, 오류, 지연, 키 없음, JSON 검사, 중복 단어, 시작 때 준비, 빈 입력, 키 비노출.

실행: python eval/test_sentence.py   (저장소 루트에서)
실제 Gemini를 부르지 않는다. 가짜 호출로 대신하므로 네트워크와 키가 필요 없다.
"""
import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ["GEMINI_API_KEY"] = ""  # .env의 실제 키가 읽혀 Gemini를 부르지 않게 비워 둔다

from fastapi.testclient import TestClient  # noqa: E402

import server.main as srv  # noqa: E402
import server.sentence as sen  # noqa: E402

FAKE_KEY = "FAKE-KEY-DO-NOT-LEAK"
calls: list[tuple[list[str], bool]] = []


def use_llm(behavior):
    """키를 넣고 LLM 호출을 behavior(words, is_question) 코루틴으로 바꾼다."""
    os.environ["GEMINI_API_KEY"] = FAKE_KEY
    calls.clear()

    async def fake(api_key, words, is_question):
        calls.append((list(words), is_question))
        return await behavior(words, is_question)

    sen._call_llm = fake


def llm_json(sentence="교통카드 충전 방법을 알고 싶어요.", used=("교통카드", "충전", "방법"), need_retry=False):
    return json.dumps({"sentence": sentence, "used_words": list(used), "need_retry": need_retry}, ensure_ascii=False)


def run(words, is_question=True):
    return asyncio.run(sen.make_sentence(words, is_question))


def test_no_key_uses_template():
    os.environ.pop("GEMINI_API_KEY", None)
    assert run(["교통카드", "충전", "방법"]) == {
        "sentence": "교통카드 충전 방법을 알고 싶어요.",
        "source": "template",
    }


def test_llm_success_called_once():
    async def ok(words, q):
        return llm_json("  교통카드 충전 방법을 알고 싶어요.  ")

    use_llm(ok)
    assert run(["교통카드", "충전", "방법"]) == {
        "sentence": "교통카드 충전 방법을 알고 싶어요.",
        "source": "llm",
    }
    assert calls == [(["교통카드", "충전", "방법"], True)], calls


def test_error_falls_back():
    async def boom(words, q):
        raise RuntimeError(f"요청 실패 key={FAKE_KEY}")

    use_llm(boom)
    assert run(["엘리베이터", "어디"]) == {"sentence": "엘리베이터는 어디에 있나요?", "source": "template"}


def test_timeout_falls_back():
    async def slow(words, q):
        await asyncio.sleep(5)
        return "늦은 문장"

    use_llm(slow)
    os.environ["LLM_TIMEOUT_SEC"] = "0.1"
    try:
        assert run(["엘리베이터", "어디"])["source"] == "template"
    finally:
        os.environ.pop("LLM_TIMEOUT_SEC")


def test_unusable_output_falls_back():
    cases = {
        "빈 응답": "",
        "JSON 아님": "교통카드 충전 방법을 알고 싶어요.",
        "객체 아님": "[1, 2]",
        "필드 없음": json.dumps({"sentence": "문장"}),
        "문장 비어 있음": llm_json(""),
        "줄바꿈": llm_json("첫 줄\n둘째 줄"),
        "100자 초과": llm_json("가" * 101),
        "입력에 없는 단어": llm_json(used=("교통카드", "충전", "복지카드")),
        "단어를 빠뜨림": llm_json("교통카드 충전이에요.", used=("교통카드", "충전")),
        "used_words 비어 있음": llm_json(used=()),
    }
    for name, bad in cases.items():

        async def odd(words, q, bad=bad):
            return bad

        use_llm(odd)
        assert run(["교통카드", "충전", "방법"]) == {
            "sentence": "교통카드 충전 방법을 알고 싶어요.",
            "source": "template",
        }, name


def test_reject_reason_logged_without_content():
    secret = "비밀내용문장"

    async def bad(words, q):
        return llm_json(secret, used=("없는단어",))

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture()
    sen.log.addHandler(handler)
    try:
        use_llm(bad)
        run(["엘리베이터", "어디"])
    finally:
        sen.log.removeHandler(handler)
    text = " ".join(r.getMessage() for r in records)
    assert "입력에 없는 단어" in text and secret not in text, text


def test_all_input_words_must_be_in_used_words():
    async def ok(words, q):
        return llm_json("엘리베이터는 어디에 있나요?", used=("어디", "엘리베이터"))  # 순서는 상관없다

    use_llm(ok)
    assert run(["엘리베이터", "어디"]) == {"sentence": "엘리베이터는 어디에 있나요?", "source": "llm"}

    async def omit(words, q):
        return llm_json("엘리베이터는 어디에 있나요?", used=("엘리베이터",))

    use_llm(omit)
    assert run(["엘리베이터", "어디"]) == {"sentence": "엘리베이터는 어디에 있나요?", "source": "template"}


def test_need_retry_is_not_replaced_by_template():
    async def retry(words, q):
        return llm_json("", used=(), need_retry=True)

    use_llm(retry)
    assert run(["어디", "방법", "교통카드"], False) == {"sentence": "", "source": "llm", "retry": True}
    assert run(["엘리베이터", "어디"]) == {"sentence": "", "source": "llm", "retry": True}  # 문장 틀이 있어도 쓰지 않는다


def test_api_need_retry_uses_word_retry_format():
    async def retry(words, q):
        return llm_json("", used=(), need_retry=True)

    use_llm(retry)
    with TestClient(srv.app) as client:
        with client.websocket_connect("/ws/events") as ev:
            res = client.post("/api/sentence", json={"words": ["어디", "방법", "교통카드"], "is_question": False})
            assert res.status_code == 200
            assert res.json() == srv.RETRY_WORD, res.json()
            seen = []
            for _ in range(5):
                m = ev.receive_json()
                seen.append(m["type"])
                if m["type"] == "word":
                    assert m["status"] == "retry" and m["word"] is None
                    break
            assert "word" in seen and "sentence" not in seen, seen


def test_merge_words_keeps_max_confidence():
    from server.conversation import merge_words

    got = merge_words([
        {"word": "엘리베이터", "confidence": 0.8},
        {"word": "엘리베이터", "confidence": 0.9},
        {"word": "어디", "confidence": 0.7},
        {"word": "엘리베이터", "confidence": 0.75},
    ])
    assert got == [
        {"word": "엘리베이터", "confidence": 0.9},
        {"word": "어디", "confidence": 0.7},
        {"word": "엘리베이터", "confidence": 0.75},
    ], got


def test_prompt_has_new_rules():
    assert "need_retry" in sen._SYSTEM_PROMPT and "알고 싶어요" in sen._SYSTEM_PROMPT
    assert sen._SYSTEM_PROMPT.count("→") == 4


def test_merge_repeats():
    assert sen.merge_repeats(["엘리베이터", "엘리베이터", "어디"]) == ["엘리베이터", "어디"]
    assert sen.merge_repeats(["엘리베이터", "어디", "엘리베이터"]) == ["엘리베이터", "어디", "엘리베이터"]  # 떨어진 중복은 유지
    assert sen.merge_repeats(["충전", "충전", "충전"]) == ["충전"]
    assert sen.merge_repeats([]) == []


def test_merge_applies_to_llm_and_template():
    async def echo(words, q):
        return llm_json("엘리베이터는 어디에 있나요?", used=("엘리베이터", "어디"))

    use_llm(echo)
    run(["엘리베이터", "엘리베이터", "어디"])
    assert calls == [(["엘리베이터", "어디"], True)], calls  # LLM에는 합친 단어를 보낸다
    os.environ["GEMINI_API_KEY"] = ""
    assert run(["엘리베이터", "엘리베이터", "어디"]) == {"sentence": "엘리베이터는 어디에 있나요?", "source": "template"}
    async def odd(words, q):
        return "JSON 아님"
    use_llm(odd)
    assert run(["어디", "엘리베이터", "어디"])["sentence"] == "어디 엘리베이터 어디?"  # 떨어진 같은 단어는 그대로


def test_prepare_builds_client_without_network():
    os.environ["GEMINI_API_KEY"] = FAKE_KEY
    sen._client = None
    attempts = []
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def no_connect(self, *a, **k):
        attempts.append(a)
        raise AssertionError("네트워크 연결을 시도했다")

    def no_dns(*a, **k):
        attempts.append(a)
        raise AssertionError("이름 조회를 시도했다")

    socket.socket.connect, socket.getaddrinfo = no_connect, no_dns
    try:
        sen.prepare()
    finally:
        socket.socket.connect, socket.getaddrinfo = real_connect, real_getaddrinfo
    assert sen._client is not None and sen._client_key == FAKE_KEY
    assert attempts == [], attempts
    os.environ["GEMINI_API_KEY"] = ""


def test_prepare_runs_at_server_start_and_failure_is_not_fatal():
    os.environ["GEMINI_API_KEY"] = FAKE_KEY
    sen._client = None
    with TestClient(srv.app):  # with 블록이 시작 단계(lifespan)를 실행한다
        assert sen._client is not None
    sen._client = None
    orig = sen._get_client

    def boom(key):
        raise RuntimeError(f"key={key}")

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture()
    sen.log.addHandler(handler)
    sen._get_client = boom
    try:
        with TestClient(srv.app) as client:  # 준비가 실패해도 서버는 정상 시작한다
            assert client.get("/api/config").status_code == 200
    finally:
        sen._get_client = orig
        sen.log.removeHandler(handler)
        os.environ["GEMINI_API_KEY"] = ""
    text = " ".join(r.getMessage() for r in records)
    assert "RuntimeError" in text and FAKE_KEY not in text, text


def test_no_key_does_not_import_genai():
    code = (
        "import os, sys; os.environ['GEMINI_API_KEY']=''; os.environ['SIGNLENS_MOCK']='1'\n"
        "from fastapi.testclient import TestClient\n"
        "import server.main as m\n"
        "with TestClient(m.app): pass\n"
        "print('google.genai' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip().endswith("False"), (out.stdout, out.stderr[-300:])


def test_invalid_timeout_env_uses_default():
    os.environ["LLM_TIMEOUT_SEC"] = ""
    try:
        assert sen.llm_timeout() == sen.DEFAULT_TIMEOUT_SEC
    finally:
        os.environ.pop("LLM_TIMEOUT_SEC")


def test_http_timeout_has_ten_second_floor():
    try:
        os.environ["LLM_TIMEOUT_SEC"] = "2"
        assert sen._http_timeout_ms() == 10000  # 10초 미만 기한은 Gemini API가 거부한다
        assert sen.llm_timeout() == 2.0  # 응답을 기다리는 제한은 그대로 2초
        os.environ["LLM_TIMEOUT_SEC"] = "15"
        assert sen._http_timeout_ms() == 15000
    finally:
        os.environ.pop("LLM_TIMEOUT_SEC", None)


def test_model_env():
    os.environ["LLM_MODEL"] = ""
    assert sen.DEFAULT_MODEL == "gemini-3.1-flash-lite"
    assert sen.llm_model() == "gemini-3.1-flash-lite"
    os.environ["LLM_MODEL"] = "test-model"
    try:
        assert sen.llm_model() == "test-model"
    finally:
        os.environ.pop("LLM_MODEL")


def test_key_not_in_logs():
    async def boom(words, q):
        raise RuntimeError(f"key={FAKE_KEY}")

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture()
    sen.log.addHandler(handler)
    try:
        use_llm(boom)
        run(["엘리베이터", "어디"])
    finally:
        sen.log.removeHandler(handler)
    assert records, "경고 로그가 남아야 한다"
    assert all(FAKE_KEY not in r.getMessage() for r in records)


def test_api_format_and_empty_words():
    os.environ.pop("GEMINI_API_KEY", None)
    with TestClient(srv.app) as client:
        res = client.post("/api/sentence", json={"words": ["엘리베이터", "어디"], "is_question": True})
        assert res.status_code == 200
        assert res.json() == {"sentence": "엘리베이터는 어디에 있나요?", "source": "template"}
        empty = client.post("/api/sentence", json={"words": [], "is_question": False})
        assert empty.status_code == 400


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("통과:", name)
    print(f"{len(tests)}개 확인 완료")
