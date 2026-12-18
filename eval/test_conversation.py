"""#15 대화 모드 확인: 문장 2개 대화, 다시 입력, 수동 문장 끝, 15초 제한, 단어 모드.

실행: python eval/test_conversation.py   (저장소 루트에서)
임시 인식기(SIGNLENS_MOCK=1) 기준이다. 대기 시간은 테스트에서 짧게 줄인다.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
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
                     "words": [{"word": w, "confidence": 0.8} for w in ["장애인", "등록", "방법"]]}, u
        assert recv(tab, "sentence")["sentence"] == "장애인 등록은 어떻게 하나요?"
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
        assert u["id"] == 2 and [w["word"] for w in u["words"]] == ["서류", "어디"], u
        assert recv(tab, "sentence")["sentence"] == "서류는 어디에서 받나요?"
        assert recv(tab, "state")["state"] == "confirming"
        send(tab, type="again")
        assert recv(tab, "state")["state"] == "signing"
        send(tab, type="conversation_end")
        assert recv(tab, "state")["state"] == "idle"
    assert sentence_calls == [["장애인", "등록", "방법"], ["서류", "어디"]], sentence_calls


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
    assert not any(isinstance(v, (list, bytes, dict)) for v in vars(srv.conv).values())  # 프레임을 쌓지 않는다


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
