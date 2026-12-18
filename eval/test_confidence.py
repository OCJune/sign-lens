"""#9 낮은 확률 확인: 기준값보다 낮으면 단어를 추측하지 않고 retry로 돌린다.

실행: python eval/test_confidence.py   (저장소 루트에서)
"""
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("SIGNLENS_CONF_THRESHOLD", None)

from fastapi.testclient import TestClient  # noqa: E402

import server.confidence as conf  # noqa: E402
import server.conversation as convmod  # noqa: E402
import server.main as srv  # noqa: E402

WORD = lambda c: {"status": "ok", "word": "충전", "confidence": c, "is_question": True}  # noqa: E731
UTT = lambda *cs: {  # noqa: E731
    "status": "ok",
    "words": [{"word": w, "confidence": c} for w, c in zip(["엘리베이터", "어디"], cs)],
    "is_question": True,
}


def test_threshold_env():
    os.environ.pop("SIGNLENS_CONF_THRESHOLD", None)
    assert conf.conf_threshold() == 0.7
    for bad in ("", "abc", "0", "1.5", "-1"):
        os.environ["SIGNLENS_CONF_THRESHOLD"] = bad
        assert conf.conf_threshold() == 0.7, bad
    os.environ["SIGNLENS_CONF_THRESHOLD"] = "0.5"
    assert conf.conf_threshold() == 0.5
    os.environ.pop("SIGNLENS_CONF_THRESHOLD")


def test_word_gate():
    assert conf.gate_word(WORD(0.91))["word"] == "충전"
    assert conf.gate_word(WORD(0.7))["word"] == "충전"  # 기준값과 같으면 통과
    low = conf.gate_word(WORD(0.69))
    assert low["status"] == "retry" and low["word"] is None and low["confidence"] == 0.69
    assert conf.gate_word({"status": "ok", "word": "충전", "is_question": True})["status"] == "retry"  # 확률 없음
    retry = {"status": "retry", "word": None, "confidence": 0.2, "is_question": False}
    assert conf.gate_word(retry) == retry


def test_utterance_gate():
    assert conf.gate_utterance(UTT(0.9, 0.8))["status"] == "ok"
    low = conf.gate_utterance(UTT(0.9, 0.3))  # 한 단어만 낮아도 문장 전체를 다시 받는다
    assert low == {"status": "retry", "words": [], "is_question": False}
    assert conf.gate_utterance({"status": "ok", "words": [], "is_question": False})["status"] == "retry"


def test_word_mode_low_confidence_over_websocket():
    orig = srv.recognize
    srv.recognize = lambda frames, force_retry=False: WORD(0.4)
    try:
        with TestClient(srv.app) as client, client.websocket_connect("/ws/events") as tab, \
                client.websocket_connect("/ws/capture") as phone:
            phone.send_text('{"type": "word_start"}')
            phone.send_bytes(b"\xff\xd8x\xff\xd9")  # 더미 바이트. 영상이 아니다.
            phone.send_text('{"type": "word_end"}')
            res = phone.receive_json()
            assert res["status"] == "retry" and res["word"] is None, res
            assert tab.receive_json()["status"] == "retry"
    finally:
        srv.recognize = orig


def test_conversation_low_confidence_does_not_call_sentence():
    calls = []
    orig_rec, orig_make = convmod.recognize_utterance, convmod.make_sentence
    convmod.recognize_utterance = lambda count: UTT(0.9, 0.3)

    async def spy(words, q):
        calls.append(words)
        return await orig_make(words, q)

    convmod.make_sentence = spy
    sent = []

    async def emit(msg):
        sent.append(msg)

    async def go():
        conv = convmod.Conversation(emit)
        await conv.signal({"type": "conversation_start"})
        conv.frames = 5
        await conv._finish()
        return conv

    try:
        conv = asyncio.run(go())
    finally:
        convmod.recognize_utterance, convmod.make_sentence = orig_rec, orig_make
    utterance = [m for m in sent if m["type"] == "utterance"][0]
    assert utterance["status"] == "retry" and utterance["words"] == []
    assert calls == [] and not any(m["type"] == "sentence" for m in sent)  # 문장화를 부르지 않는다
    assert conv.state == "signing"  # 다시 입력을 받는다


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("통과:", name)
    print(f"{len(tests)}개 확인 완료")
