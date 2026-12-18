"""#2 영상 전송 확인: 프레임이 서버에 도착하고, 저장하는 코드가 없는지 본다.

실행: python eval/test_capture.py   (저장소 루트에서)
"""
import json
import os
import re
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


def test_frames_arrive():
    received.clear()
    with client.websocket_connect("/ws/capture") as phone:
        send(phone, type="word_start")
        for _ in range(7):
            phone.send_bytes(b"\xff\xd8jpeg\xff\xd9")
        send(phone, type="word_end")
        assert phone.receive_json()["status"] == "ok"
    assert received == [7], received


def test_no_video_saved():
    """영상 저장 0건: 저장용 호출이 코드에 없고, 실행 뒤 새 파일도 없다."""
    banned = re.compile(r"imwrite|VideoWriter|MediaRecorder|write_bytes|open\([^)]*['\"]wb")
    for folder in ("capture", "server", "model"):
        for p in (ROOT / folder).rglob("*"):
            if p.suffix in {".py", ".js", ".html"}:
                code = "\n".join(l for l in p.read_text(encoding="utf-8").splitlines()
                                 if not l.lstrip().startswith(("#", "//")))
                assert not banned.search(code), f"{p}: 저장 호출 발견"
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.mp4", "*.webm", "*.avi"):
        assert not list(ROOT.glob(f"**/{ext}")) or all(
            "node_modules" in str(p) or ".git" in p.parts for p in ROOT.glob(f"**/{ext}")
        ), ext


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
