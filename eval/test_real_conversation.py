"""#24 대화 모드 실제 인식 경로(짧은 멈춤 = 단어 경계, 긴 멈춤 = 문장 끝). 합성 좌표를 쓴다.

실행: python eval/test_real_conversation.py   (저장소 루트에서)
실제 사람이나 영상이 아니다. 좌표 추출(process_frame)만 합성 좌표로 바꿔 끼운다.
시연 대본의 단어 순서와 다른 순서로 말해도 그대로 나오는지 본다.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update({"SIGNLENS_MOCK": "0", "SIGNLENS_INPUT_MODE": "conversation", "SIGNLENS_SENTENCE_PAUSE": "1.0",
                   "SIGNLENS_WORD_PAUSE": "0.3", "SIGNLENS_MAX_SENTENCE": "20"})
os.environ["GEMINI_API_KEY"] = ""  # .env의 실제 키가 읽혀 Gemini를 부르지 않게 비워 둔다

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import model.word_recognizer as wr  # noqa: E402
import server.extract as ex  # noqa: E402
import server.main as srv  # noqa: E402
from model import build_templates as bt  # noqa: E402
from model import synth  # noqa: E402
from model.similarity import SimilarityRecognizer  # noqa: E402
from model.test_word_recognition import make_dataset  # noqa: E402

PACE = 1 / 30
FRAMES: list = []
ex.process_frame = lambda jpeg: FRAMES[int(jpeg)]
ex.max_pending = lambda: 10000
synth.WORD_PARAMS[9] = (5.0, 4.0, 0.3)  # 기준 동작에 없는 움직임


def send(ws, **m):
    ws.send_text(json.dumps(m))


def recv(ws, kind):
    while True:
        m = ws.receive_json()
        if m["type"] == kind:
            return m


def idle(n):
    return synth.sign_frames(0, 3, frames=0, lead=n, tail=0)


def sentence(words, gap=14, end=40):
    """단어 사이는 짧은 멈춤(gap 프레임 = 0.47초), 끝에는 긴 멈춤(end 프레임 = 1.3초)."""
    out = []
    for i, w in enumerate(words):
        out += synth.sign_frames(w, 3, np.random.default_rng(5000 + 10 * w + i), frames=28, lead=0, tail=0)
        out += idle(gap if i < len(words) - 1 else end)
    return out


def play(phone, frames, pace=PACE):
    base = len(FRAMES)
    FRAMES.extend(frames)
    start = time.perf_counter()
    for i in range(len(frames)):
        phone.send_bytes(str(base + i).encode())
        time.sleep(max(0.0, start + (i + 1) * pace - time.perf_counter()))  # 늦어진 만큼 덜 쉬어 간격이 밀리지 않게 한다


def session(fn):
    def run():
        with tempfile.TemporaryDirectory() as d:
            make_dataset(Path(d) / "capture")
            bt.build(Path(d) / "capture", Path(d) / "tpl", {"s04"}, max_per_word=4)
            wr.set_recognizer(SimilarityRecognizer.load(Path(d) / "tpl"))
            FRAMES.clear()
            srv.conv.state, srv.conv.frames, srv.conv.utterance_id = "idle", 0, 0
            try:
                with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, \
                        c.websocket_connect("/ws/capture") as ph:
                    assert recv(tab, "state")["state"] == "idle"
                    send(tab, type="conversation_start")
                    assert recv(tab, "state")["state"] == "signing"
                    fn(tab, ph)
                    send(tab, type="conversation_end")
            finally:
                wr.set_recognizer(None)
    return run


@session
def test_sentences_split_by_pauses_in_any_order(tab, ph):
    play(ph, sentence([3, 0, 4]))  # 엘리베이터, 교통카드, 어디 (시연 대본 순서가 아니다)
    u = recv(tab, "utterance")
    assert u["status"] == "ok" and [w["word"] for w in u["words"]] == ["엘리베이터", "교통카드", "어디"], u
    assert u["is_question"] is False and all(0 < w["confidence"] <= 1 for w in u["words"])
    assert recv(tab, "sentence")["id"] == u["id"]
    assert recv(tab, "state")["state"] == "confirming"
    # 좌표를 현재 문장 동안만 둔다
    assert srv.conv._seg == [] and srv.conv._word_tasks == [] and srv.conv._extractor.coords == []
    send(tab, type="again")
    assert recv(tab, "state")["state"] == "signing"
    play(ph, sentence([4, 1, 2, 3]))  # 어디, 충전, 방법, 엘리베이터
    u = recv(tab, "utterance")
    assert u["id"] == 2 and [w["word"] for w in u["words"]] == ["어디", "충전", "방법", "엘리베이터"], u


@session
def test_no_sentence_for_still_hand(tab, ph):
    play(ph, synth.sign_frames(-1, 3, frames=40, lead=0, tail=40))  # 손을 든 채 가만히 있다
    time.sleep(1.0)
    assert srv.conv.utterance_id == 0 and srv.conv.state == "signing"


@session
def test_unknown_motion_makes_whole_sentence_retry(tab, ph):
    play(ph, sentence([3, 9, 4]))  # 가운데가 기준 동작에 없는 움직임
    u = recv(tab, "utterance")
    assert u["status"] == "retry" and u["words"] == [], u
    assert srv.conv.state == "signing"  # 추측하지 않고 다시 입력을 받는다


@session
def test_no_input_during_confirm_is_ignored(tab, ph):
    play(ph, sentence([0, 1]))
    recv(tab, "utterance")
    recv(tab, "sentence")
    assert recv(tab, "state")["state"] == "confirming"
    before = len(FRAMES)
    play(ph, sentence([2, 3]))  # 확인 버튼으로 뻗는 손
    time.sleep(0.5)
    assert srv.conv.utterance_id == 1 and srv.conv.state == "confirming" and srv.conv._seg == []
    assert before > 0


@session
def test_window_mode_continuous_words_without_pause(tab, ph):
    """멈춤 없이 이어서 한 문장. 기준 동작은 15fps로 촬영한 것이라 같은 속도로 보낸다."""
    os.environ["SIGNLENS_SEGMENT"] = "window"
    try:
        for order in ([4, 1, 3], [0, 2, 3, 1]):
            frames = []
            for i, w in enumerate(order):
                frames += synth.sign_frames(w, 3, np.random.default_rng(6000 + 10 * w + i), frames=28, lead=0, tail=0)
            play(ph, frames + idle(22), pace=1 / 15)
            t0 = time.monotonic()
            u = recv(tab, "utterance")
            assert u["status"] == "ok" and [w["word"] for w in u["words"]] == [synth.NAMES[w] for w in order], u
            recv(tab, "sentence")
            assert recv(tab, "state")["state"] == "confirming"
            send(tab, type="again")
            assert recv(tab, "state")["state"] == "signing"
        # 기준 동작과 먼 움직임은 없음으로 버린다
        play(ph, synth.sign_frames(9, 3, frames=40, lead=0, tail=0) + idle(22), pace=1 / 15)
        assert recv(tab, "utterance")["status"] == "retry"
    finally:
        del os.environ["SIGNLENS_SEGMENT"]


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("OK:", n)
