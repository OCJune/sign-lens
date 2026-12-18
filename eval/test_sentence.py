"""#5 문장화 확인: LLM 성공, 오류, 지연, 키 없음, 형식 오류, 빈 입력, 키 비노출.

실행: python eval/test_sentence.py   (저장소 루트에서)
실제 Gemini를 부르지 않는다. 가짜 호출로 대신하므로 네트워크와 키가 필요 없다.
"""
import asyncio
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ.pop("GEMINI_API_KEY", None)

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


def run(words, is_question=True):
    return asyncio.run(sen.make_sentence(words, is_question))


def test_no_key_uses_template():
    os.environ.pop("GEMINI_API_KEY", None)
    assert run(["장애인", "등록", "방법"]) == {
        "sentence": "장애인 등록은 어떻게 하나요?",
        "source": "template",
    }


def test_llm_success_called_once():
    async def ok(words, q):
        return "  장애인 등록은 어떻게 하나요?  "

    use_llm(ok)
    assert run(["장애인", "등록", "방법"]) == {
        "sentence": "장애인 등록은 어떻게 하나요?",
        "source": "llm",
    }
    assert calls == [(["장애인", "등록", "방법"], True)], calls


def test_error_falls_back():
    async def boom(words, q):
        raise RuntimeError(f"요청 실패 key={FAKE_KEY}")

    use_llm(boom)
    assert run(["서류", "어디"]) == {"sentence": "서류는 어디에서 받나요?", "source": "template"}


def test_timeout_falls_back():
    async def slow(words, q):
        await asyncio.sleep(5)
        return "늦은 문장"

    use_llm(slow)
    os.environ["LLM_TIMEOUT_SEC"] = "0.1"
    try:
        assert run(["서류", "어디"])["source"] == "template"
    finally:
        os.environ.pop("LLM_TIMEOUT_SEC")


def test_unusable_output_falls_back():
    for bad in ("", "첫 줄\n둘째 줄", "가" * 101):

        async def odd(words, q, bad=bad):
            return bad

        use_llm(odd)
        assert run(["서류", "어디"])["source"] == "template", bad


def test_invalid_timeout_env_uses_default():
    os.environ["LLM_TIMEOUT_SEC"] = ""
    try:
        assert sen.llm_timeout() == sen.DEFAULT_TIMEOUT_SEC
    finally:
        os.environ.pop("LLM_TIMEOUT_SEC")


def test_model_env():
    os.environ["LLM_MODEL"] = ""
    assert sen.llm_model() == sen.DEFAULT_MODEL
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
        run(["서류", "어디"])
    finally:
        sen.log.removeHandler(handler)
    assert records, "경고 로그가 남아야 한다"
    assert all(FAKE_KEY not in r.getMessage() for r in records)


def test_api_format_and_empty_words():
    os.environ.pop("GEMINI_API_KEY", None)
    with TestClient(srv.app) as client:
        res = client.post("/api/sentence", json={"words": ["서류", "어디"], "is_question": True})
        assert res.status_code == 200
        assert res.json() == {"sentence": "서류는 어디에서 받나요?", "source": "template"}
        empty = client.post("/api/sentence", json={"words": [], "is_question": False})
        assert empty.status_code == 400


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("통과:", name)
    print(f"{len(tests)}개 확인 완료")
