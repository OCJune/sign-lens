"""좌표 전용 촬영 통로(/ws/record) 확인. 합성 프레임만 쓰고 실제 영상은 쓰지 않는다.

실행: python -m pytest server/test_record.py   (저장소 루트에서, model/requirements.txt 설치 필요)
"""
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ["SIGNLENS_INPUT_MODE"] = "word"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import server.main as srv  # noqa: E402
import server.record as rec  # noqa: E402
from model.landmarks import FrameLandmarks  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".mp4", ".mov", ".avi", ".webm", ".mkv"}


class FakeExtractor:
    def extract(self, frame):
        h, w = frame.shape[:2]
        lm = FrameLandmarks(width=w, height=h)
        lm.right_hand[:] = 0.4
        lm.right_hand_detected = True
        lm.pose[:] = 0.5
        lm.pose_visibility[:] = 0.8
        lm.pose_detected = True
        return lm


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGNLENS_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setattr(rec, "get_extractor", lambda: FakeExtractor())
    monkeypatch.setattr(rec, "_active", False)
    return TestClient(srv.app)


def jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 80, 40)).save(buf, "JPEG")
    return buf.getvalue()


def send(ws, **msg):
    ws.send_text(json.dumps(msg))


def start(ws, **over):
    msg = {"type": "record_start", "word": "충전", "speaker": "s01", "is_question": True, "mirrored": True}
    msg.update(over)
    send(ws, **msg)


def test_record_saves_npz_only(client, tmp_path):
    with client.websocket_connect("/ws/record") as ws:
        start(ws)
        progress = []
        for _ in range(10):
            ws.send_bytes(jpeg())
        send(ws, type="record_stop")
        while True:
            m = ws.receive_json()
            if m["type"] == "saved":
                break
            progress.append(m)
    assert m["file"] == "충전/s01_01.npz" and m["frames"] == 10 and m["hand_frames"] == 10
    assert [p["frames"] for p in progress] == [5, 10] and all(p["hands"] for p in progress)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert [p.suffix for p in files] == [".npz"]
    assert not any(p.suffix.lower() in IMAGE_SUFFIXES for p in files)
    with np.load(files[0], allow_pickle=False) as z:
        assert z["pose"].shape == (10, 33, 4) and z["hand_ok"].tolist()[0] == [False, True]
        assert (int(z["img_w"]), int(z["img_h"])) == (64, 48)


def test_second_take_gets_next_round(client, tmp_path):
    names = []
    for _ in range(2):
        with client.websocket_connect("/ws/record") as ws:
            start(ws)
            ws.send_bytes(jpeg())
            send(ws, type="record_stop")
            names.append(ws.receive_json()["file"])
    assert names == ["충전/s01_01.npz", "충전/s01_02.npz"]


def test_bad_word_and_speaker_are_rejected_without_saving(client, tmp_path):
    with client.websocket_connect("/ws/record") as ws:
        for bad in ({"word": "../x"}, {"speaker": "홍길동"}):
            start(ws, **bad)
            assert ws.receive_json()["type"] == "error"
        ws.send_bytes(jpeg())  # 촬영이 시작되지 않았으니 무시된다
        send(ws, type="record_stop")
        assert ws.receive_json()["type"] == "error"
    assert not list(tmp_path.rglob("*"))


def test_cancel_and_disconnect_save_nothing(client, tmp_path):
    with client.websocket_connect("/ws/record") as ws:
        start(ws)
        ws.send_bytes(jpeg())
        send(ws, type="record_cancel")
    with client.websocket_connect("/ws/record") as ws:
        start(ws)
        ws.send_bytes(jpeg())
    assert not list(tmp_path.rglob("*.npz"))
    assert rec._active is False


def test_broken_frame_is_skipped(client, tmp_path):
    with client.websocket_connect("/ws/record") as ws:
        start(ws)
        ws.send_bytes(b"not a jpeg")
        ws.send_bytes(jpeg())
        send(ws, type="record_stop")
        assert ws.receive_json()["frames"] == 1


def test_only_one_recording_at_a_time(client):
    with client.websocket_connect("/ws/record") as a, client.websocket_connect("/ws/record") as b:
        start(a)
        start(b)
        assert b.receive_json()["type"] == "error"
