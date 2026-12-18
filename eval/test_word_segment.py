"""#7 한 단어 구간 확인: 구간 안의 프레임만 인식에 넘어가는지 본다.

실행: python eval/test_word_segment.py   (저장소 루트에서)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ["SIGNLENS_INPUT_MODE"] = "word"

from fastapi.testclient import TestClient  # noqa: E402

import server.main as srv  # noqa: E402

received: list[int] = []
_orig = srv.recognize
srv.recognize = lambda n, force_retry=False: (received.append(n), _orig(n, force_retry))[1]
client = TestClient(srv.app)


def send(ws, **msg):
    ws.send_text(json.dumps(msg))


def frames(ws, n):
    for _ in range(n):
        ws.send_bytes(b"\xff\xd8x\xff\xd9")


def test_only_frames_inside_segment():
    received.clear()
    with client.websocket_connect("/ws/capture") as phone:
        frames(phone, 4)            # 시작 전: 버린다
        send(phone, type="word_start")
        frames(phone, 3)
        send(phone, type="word_end")
        assert phone.receive_json()["status"] == "ok"
        frames(phone, 5)            # 끝난 뒤: 버린다
        send(phone, type="word_start")
        frames(phone, 2)
        send(phone, type="word_end")
        assert phone.receive_json()["status"] == "ok"
    assert received == [3, 2], received


def test_empty_or_unstarted_segment_asks_retry():
    received.clear()
    with client.websocket_connect("/ws/capture") as phone:
        send(phone, type="word_end")            # 시작 없이 끝
        assert phone.receive_json()["status"] == "retry"
        send(phone, type="word_start")
        send(phone, type="word_end")            # 프레임 0장
        r = phone.receive_json()
        assert r["status"] == "retry" and r["word"] is None
    assert received == [], received


def test_restart_resets_count():
    received.clear()
    with client.websocket_connect("/ws/capture") as phone:
        send(phone, type="word_start")
        frames(phone, 6)
        send(phone, type="word_start")          # 끝 신호 없이 다시 시작
        frames(phone, 1)
        send(phone, type="word_end")
        phone.receive_json()
    assert received == [1], received


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
