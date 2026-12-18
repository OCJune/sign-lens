"""#24 단어 모드 실제 인식 경로: 합성 좌표로 SIGNLENS_MOCK=0 흐름을 확인한다.

실행: python eval/test_real_word.py   (저장소 루트에서)
실제 사람이나 영상이 아니다. 좌표 추출(process_frame)만 합성 좌표로 바꿔 끼운다.
"""
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "0"
os.environ["SIGNLENS_INPUT_MODE"] = "word"

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import model.word_recognizer as wr  # noqa: E402
import server.extract as ex  # noqa: E402
import server.main as srv  # noqa: E402
from model import build_templates as bt  # noqa: E402
from model import synth  # noqa: E402
from model.similarity import SimilarityRecognizer  # noqa: E402
from model.test_word_recognition import make_dataset  # noqa: E402

FRAMES: list = []
ex.process_frame = lambda jpeg: FRAMES[int(jpeg)]  # 바이트에 적힌 번호의 합성 좌표
ex.max_pending = lambda: 1000


def send(ws, **m):
    ws.send_text(json.dumps(m))


def sign(client_ws, frames):
    FRAMES[:] = frames
    send(client_ws, type="word_start")
    for i in range(len(frames)):
        client_ws.send_bytes(str(i).encode())
    send(client_ws, type="word_end")
    return client_ws.receive_json()


def with_templates(fn):
    def run():
        with tempfile.TemporaryDirectory() as d:
            make_dataset(Path(d) / "capture")
            bt.build(Path(d) / "capture", Path(d) / "tpl", {"s04"}, max_per_word=4)
            wr.set_recognizer(SimilarityRecognizer.load(Path(d) / "tpl"))
            try:
                fn()
            finally:
                wr.set_recognizer(None)
    return run


@with_templates
def test_real_words_recognized_and_sent_to_tablet():
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as ph:
        for w in (0, 2, 3, 4):  # 평가용 화자(s04) 모양
            res = sign(ph, synth.sign_frames(w, 3, np.random.default_rng(9000 + w)))
            assert res["status"] == "ok" and res["word"] == synth.NAMES[w] and res["is_question"] is False, res
            assert tab.receive_json()["word"] == synth.NAMES[w]


@with_templates
def test_unclear_motion_is_retry_not_guess():
    with TestClient(srv.app) as c, c.websocket_connect("/ws/capture") as ph:
        res = sign(ph, synth.sign_frames(-1, 3))  # 가만히 있는 손
        assert res["status"] == "retry" and res["word"] is None, res
        res = sign(ph, [f for f in synth.sign_frames(1, 3) if not f.right_hand_detected])  # 손이 없다
        assert res["status"] == "retry", res


def test_missing_templates_is_retry_and_server_keeps_working():
    with tempfile.TemporaryDirectory() as d:
        os.environ["SIGNLENS_TEMPLATE_DIR"] = d
        wr.set_recognizer(None)
        try:
            with TestClient(srv.app) as c, c.websocket_connect("/ws/capture") as ph:
                assert sign(ph, synth.sign_frames(1, 3))["status"] == "retry"
                assert c.get("/api/config").json()["mock"] is False
        finally:
            del os.environ["SIGNLENS_TEMPLATE_DIR"]


def test_slow_extraction_does_not_block_loop_and_skips_old_frames():
    async def main():
        calls = []

        def slow(jpeg):
            time.sleep(0.05)
            calls.append(jpeg)
            return synth.sign_frames(1, 0)[10]

        ex.process_frame = slow
        ex.max_pending = lambda: 3
        fe = ex.FrameExtractor()
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.create_task(ticker())
        t0 = time.monotonic()
        for i in range(60):  # 변환(프레임당 50ms)보다 훨씬 빠르게 밀어 넣는다
            fe.submit(str(i).encode())
            await asyncio.sleep(0.005)
        coords = await fe.flush(timeout=5)
        elapsed = time.monotonic() - t0
        t.cancel()
        assert fe.dropped > 0 and len(coords) < 60, (fe.dropped, len(coords))
        assert b"59" in calls  # 가장 최근 프레임은 처리한다
        assert ticks >= max(5, elapsed / 0.1), (ticks, elapsed)  # 변환 중에도 이벤트 루프가 계속 돈다

    try:
        asyncio.run(main())
    finally:
        ex.process_frame = lambda jpeg: FRAMES[int(jpeg)]
        ex.max_pending = lambda: 1000


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("OK:", n)
