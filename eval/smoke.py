"""임시 데이터로 단어 → 문장 → 태블릿 이벤트까지 이어지는지 확인한다.

실행: SIGNLENS_MOCK=1 python eval/smoke.py   (저장소 루트에서)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "1"
os.environ["SIGNLENS_INPUT_MODE"] = "word"
os.environ["GEMINI_API_KEY"] = ""  # .env의 실제 키가 읽혀 Gemini를 부르지 않게 비워 둔다

from fastapi.testclient import TestClient  # noqa: E402

from server.main import app  # noqa: E402

script = json.loads((ROOT / "eval" / "demo_script.json").read_text(encoding="utf-8"))
client = TestClient(app)

with client.websocket_connect("/ws/events") as tablet, client.websocket_connect("/ws/capture") as phone:
    for scene in script:
        words = []
        for _ in scene["words"]:
            phone.send_text(json.dumps({"type": "word_start"}))
            phone.send_bytes(b"x")  # 프레임 대신 더미. 서버는 개수만 센다.
            phone.send_text(json.dumps({"type": "word_end"}))
            assert phone.receive_json()["status"] == "ok"
            words.append(tablet.receive_json()["word"])
        assert words == scene["words"], words
        res = client.post("/api/sentence", json={"words": words, "is_question": True})
        assert res.json() == {"sentence": scene["sentence"], "source": "template"}, res.json()
        assert tablet.receive_json()["sentence"] == scene["sentence"]
    phone.send_text(json.dumps({"type": "word_start"}))
    phone.send_text(json.dumps({"type": "word_end", "mock_retry": True}))
    assert phone.receive_json()["status"] == "retry"
    assert tablet.receive_json()["status"] == "retry"

print("OK: 대본 2장면과 다시 입력 흐름 통과")
