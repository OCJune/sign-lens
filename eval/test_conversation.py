"""#15 대화 모드 확인: 문장 2개 대화, 다시 입력, 수동 문장 끝, 15초 제한, 단어 모드.

실행: python eval/test_conversation.py   (저장소 루트에서)
임시 인식기(SIGNLENS_MOCK=1) 기준이다. 대기 시간은 테스트에서 짧게 줄인다.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ["GEMINI_API_KEY"] = ""  # .env의 실제 키가 읽혀 Gemini를 부르지 않게 비워 둔다
os.environ["SIGNLENS_INPUT_MODE"] = "conversation"
os.environ["SIGNLENS_SENTENCE_PAUSE"] = "0.05"
os.environ["SIGNLENS_MAX_SENTENCE"] = "0.3"

from fastapi.testclient import TestClient  # noqa: E402

import model.recognizer as rec  # noqa: E402
import server.conversation as convmod  # noqa: E402
import server.main as srv  # noqa: E402

sentence_calls: list[list[str]] = []
_orig_make = convmod.make_sentence


async def _counting_make(w, q):
    sentence_calls.append(list(w))
    return await _orig_make(w, q)


convmod.make_sentence = _counting_make


def send(ws, **msg):
    ws.send_text(json.dumps(msg))


def frames(ws, n=5):
    for _ in range(n):
        ws.send_bytes(b"\xff\xd8x\xff\xd9")  # 더미 바이트. 영상이 아니다.


def recv(ws, kind):
    """kind 종류의 다음 메시지를 받는다."""
    while True:
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg


def start(tab):
    """연결 직후 상태(idle)를 받고, 대화를 시작해 signing 상태까지 받는다."""
    assert recv(tab, "state")["state"] == "idle"
    send(tab, type="conversation_start")
    assert recv(tab, "state")["state"] == "signing"


def fresh():
    rec._next_sentence = 0
    sentence_calls.clear()
    srv.conv.state, srv.conv.frames, srv.conv.utterance_id = "idle", 0, 0
    srv.conv._busy = False


def test_two_sentence_conversation():
    fresh()
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
        assert recv(tab, "state")["state"] == "idle"
        send(tab, type="conversation_start")
        assert recv(tab, "state") == {"type": "state", "state": "signing", "recognizing": True}

        # 문장 1: 손 내림 신호 뒤 대기 시간이 지나면 자동으로 끝난다
        frames(phone)
        send(phone, type="mock_hands_down")
        u = recv(tab, "utterance")
        assert u == {"type": "utterance", "id": 1, "status": "ok", "is_question": True,
                     "words": [{"word": w, "confidence": 0.8} for w in ["교통카드", "충전", "방법"]]}, u
        assert recv(tab, "sentence")["sentence"] == "교통카드 충전 방법을 알고 싶어요."
        assert recv(tab, "state")["state"] == "confirming"

        # 확인 중에는 수어를 인식하지 않는다 (확인 버튼으로 뻗는 손)
        frames(phone, 10)
        send(phone, type="mock_hands_down")
        send(tab, type="confirm")
        assert recv(tab, "state")["state"] == "speaking"
        frames(phone, 10)
        assert srv.conv.frames == 0
        send(tab, type="speak_done")
        assert recv(tab, "state")["state"] == "reply"
        frames(phone, 10)
        assert srv.conv.frames == 0
        send(tab, type="reply_done")
        assert recv(tab, "state")["state"] == "signing"

        # 문장 2
        frames(phone)
        send(phone, type="mock_hands_down")
        u = recv(tab, "utterance")
        assert u["id"] == 2 and [w["word"] for w in u["words"]] == ["엘리베이터", "어디"], u
        assert recv(tab, "sentence")["sentence"] == "엘리베이터는 어디에 있나요?"
        assert recv(tab, "state")["state"] == "confirming"
        send(tab, type="again")
        assert recv(tab, "state")["state"] == "signing"
        send(tab, type="conversation_end")
        assert recv(tab, "state")["state"] == "idle"
    assert sentence_calls == [["교통카드", "충전", "방법"], ["엘리베이터", "어디"]], sentence_calls


def test_retry_then_manual_sentence_end():
    fresh()
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
        start(tab)
        frames(phone)
        send(phone, type="sentence_end", mock_retry=True)  # 불분명한 동작
        u = recv(tab, "utterance")
        assert u == {"type": "utterance", "id": 1, "status": "retry", "words": [], "is_question": False}, u
        assert srv.conv.state == "signing" and sentence_calls == []  # 문장화는 부르지 않는다
        frames(phone)
        send(phone, type="sentence_end")  # 자동 구분이 실패해 사람이 누른다
        u = recv(tab, "utterance")
        assert u["id"] == 2 and u["status"] == "ok", u
        assert recv(tab, "state")["state"] == "confirming"
        send(tab, type="conversation_end")
        recv(tab, "state")
    assert len(sentence_calls) == 1


def test_idle_hands_down_without_frames_is_ignored():
    fresh()
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
        start(tab)
        send(phone, type="mock_hands_down")  # 동작이 없었으니 문장으로 보지 않는다
        import time
        time.sleep(0.3)
        assert srv.conv.utterance_id == 0
        send(tab, type="conversation_end")
        assert recv(tab, "state")["state"] == "idle"


def test_sentence_over_limit_is_cut():
    fresh()
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
        start(tab)
        frames(phone, 50)  # 끝 신호 없이 계속 들어온다
        u = recv(tab, "utterance")
        assert u["status"] == "retry" and u["words"] == [], u
        assert srv.conv.frames == 0 and srv.conv.state == "signing"
        frames(phone, 3)  # 다음 문장은 처음부터 센다
        send(phone, type="sentence_end")
        assert recv(tab, "utterance")["status"] == "ok"
        assert recv(tab, "state")["state"] == "confirming"
        send(tab, type="conversation_end")
        assert recv(tab, "state")["state"] == "idle"
    assert not any(v for v in vars(srv.conv).values() if isinstance(v, (list, bytes, dict)))  # 프레임과 좌표를 쌓지 않는다


def test_word_mode_still_works():
    os.environ["SIGNLENS_INPUT_MODE"] = "word"
    try:
        fresh()
        with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
            assert c.get("/api/config").json()["mode"] == "word"
            send(tab, type="conversation_start")  # 단어 모드에서는 무시한다
            send(phone, type="word_start")
            frames(phone, 2)
            send(phone, type="word_end")
            assert phone.receive_json()["status"] == "ok"
            assert tab.receive_json()["type"] == "word"
            assert srv.conv.state == "idle"
    finally:
        os.environ["SIGNLENS_INPUT_MODE"] = "conversation"


# ---- LLM을 기다리는 동안의 처리 (#5 수정) ----
slow_calls: list[list[str]] = []


def slow_make(delay=0.5):
    async def make(words, is_question):
        slow_calls.append(list(words))
        await asyncio.sleep(delay)
        return {"sentence": "느린 문장", "source": "llm"}

    return make


def with_slow_llm(fn):
    """convmod.make_sentence를 0.5초 걸리는 가짜로 바꿔 fn()을 실행하고 되돌린다."""
    saved = convmod.make_sentence
    convmod.make_sentence = slow_make()
    slow_calls.clear()
    try:
        return fn()
    finally:
        convmod.make_sentence = saved


def new_conv():
    sent: list[dict] = []

    async def emit(msg):
        sent.append(msg)

    rec._next_sentence = 0
    return convmod.Conversation(emit), sent


def test_llm_wait_does_not_process_twice():
    async def go():
        conv, sent = new_conv()
        await conv.signal({"type": "conversation_start"})
        conv.frames = 5
        task = asyncio.create_task(conv._finish())  # 문장 1을 LLM에 보내고 기다린다
        await asyncio.sleep(0.1)
        assert conv.state == "signing" and conv._busy
        for _ in range(5):
            conv.frame()  # 기다리는 동안 온 프레임은 세지 않는다
        assert conv.frames == 0 and conv._max_task is None
        await conv.signal({"type": "sentence_end"})  # 사람이 누른 문장 끝도 무시한다
        conv.hands_down()  # 손 내림 타이머도 걸지 않는다
        await asyncio.sleep(0.2)
        await task
        return conv, sent

    conv, sent = with_slow_llm(lambda: asyncio.run(go()))
    assert len(slow_calls) == 1, slow_calls  # LLM은 한 번만 부른다
    utterances = [m for m in sent if m["type"] == "utterance"]
    sentences = [m for m in sent if m["type"] == "sentence"]
    assert len(utterances) == 1 and len(sentences) == 1, sent
    assert sentences[0]["id"] == utterances[0]["id"] == 1  # 문장의 id는 그 문장을 만든 utterance의 id
    assert conv.state == "confirming" and conv.frames == 0 and not conv._busy


def test_llm_wait_over_websocket():
    fresh()

    def run():
        with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
            start(tab)
            frames(phone)
            send(phone, type="mock_hands_down")  # 타이머가 문장을 끝내고 LLM을 기다린다
            u = recv(tab, "utterance")
            frames(phone, 5)  # 기다리는 동안 프레임과 문장 끝이 더 온다
            send(phone, type="sentence_end")
            send(phone, type="mock_hands_down")
            import time
            time.sleep(0.2)
            s = recv(tab, "sentence")
            assert recv(tab, "state")["state"] == "confirming"
            send(tab, type="conversation_end")
            assert recv(tab, "state")["state"] == "idle"
            return u, s

    u, s = with_slow_llm(run)
    assert len(slow_calls) == 1, slow_calls
    assert s["id"] == u["id"] == 1, (u, s)


def test_again_and_reply_done_reset_frames_and_timers():
    async def go(kind, state):
        conv, _ = new_conv()
        await conv.signal({"type": "conversation_start"})
        conv.state = state
        conv.frames = 7  # 앞 문장에서 남은 값
        stale = asyncio.create_task(asyncio.sleep(10))
        conv._max_task = stale
        await conv.signal({"type": kind})
        await asyncio.sleep(0)
        assert conv.state == "signing"
        assert conv.frames == 0 and conv._max_task is None and conv._pause_task is None
        assert stale.cancelled()  # 남은 15초 타이머는 취소되고, 다음 문장에서 처음부터 다시 건다
        conv.frame()
        assert conv.frames == 1 and conv._max_task is not None
        conv._cancel_timers()

    asyncio.run(go("again", "confirming"))
    asyncio.run(go("reply_done", "reply"))


def test_conversation_end_during_llm_wait_drops_late_sentence():
    async def go():
        conv, sent = new_conv()
        await conv.signal({"type": "conversation_start"})
        conv.frames = 5
        task = asyncio.create_task(conv._finish())
        await asyncio.sleep(0.1)
        await conv.signal({"type": "conversation_end"})  # LLM을 기다리는 중에 대화가 끝난다
        assert conv.state == "idle" and not conv._busy
        await conv.signal({"type": "conversation_start"})  # 곧바로 새 대화를 시작해도
        conv.frame()
        assert conv.frames == 1  # 늦은 처리에 막히지 않고 프레임을 센다
        conv._cancel_timers()  # 이 시험에서는 15초 제한 타이머가 끼어들지 않게 한다
        await task
        return conv, sent

    conv, sent = with_slow_llm(lambda: asyncio.run(go()))
    assert not any(m["type"] == "sentence" for m in sent), sent  # 늦게 도착한 문장은 버린다
    assert conv.state == "signing" and conv.frames == 1 and not conv._busy
    states = [m["state"] for m in sent if m["type"] == "state"]
    assert "confirming" not in states, states


def test_llm_need_retry_asks_again_and_stays_signing():
    fresh()
    real = convmod.make_sentence

    async def retry(w, q):
        sentence_calls.append(list(w))
        return {"sentence": "", "source": "llm", "retry": True}

    convmod.make_sentence = retry
    try:
        with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
            start(tab)
            frames(phone)
            send(phone, type="mock_hands_down")
            assert recv(tab, "utterance")["status"] == "ok"
            u = recv(tab, "utterance")  # 단어를 이어 붙인 문장 대신 기존 retry 형식
            assert u == {"type": "utterance", "id": 1, "status": "retry", "words": [], "is_question": False}, u
            assert srv.conv.state == "signing" and not srv.conv._busy
    finally:
        convmod.make_sentence = real


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
