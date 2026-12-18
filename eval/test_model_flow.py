"""학습 모델 연결 확인. 합성 좌표와 가짜 판정기를 쓴다(torch, 실제 데이터 불필요).

실행: python eval/test_model_flow.py   (저장소 루트에서)
"""
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update({"SIGNLENS_MOCK": "0", "SIGNLENS_RECOGNIZER": "model", "SIGNLENS_INPUT_MODE": "conversation",
                   "SIGNLENS_SENTENCE_PAUSE": "0.7", "SIGNLENS_WORD_PAUSE": "0.3", "GEMINI_API_KEY": "",
                   "SIGNLENS_TEMPLATE_DIR": tempfile.mkdtemp()})

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import model.word_recognizer as wr  # noqa: E402
import server.extract as ex  # noqa: E402
import server.main as srv  # noqa: E402
from model import aihub_reader as ar  # noqa: E402
from model import build_templates as bt  # noqa: E402
from model import synth  # noqa: E402
from model.similarity import OTHER, SimilarityRecognizer  # noqa: E402

FRAMES: list = []
ex.process_frame = lambda jpeg: FRAMES[int(jpeg)]
ex.max_pending = lambda: 10000


class FakeModel:
    nms_config: dict = {}

    def __init__(self, words):
        self.words, self.calls = list(words), 0

    def judge(self, seq):
        word = self.words[self.calls % len(self.words)]
        self.calls += 1
        return {"judged": {"status": "ok", "word": word, "confidence": 0.9, "is_question": False},
                "proto_word": word, "proto_ok": True, "face": np.zeros((4, 10)), "face_ok": np.zeros(4, bool)}


def test_conversation_uses_model_without_templates():
    fake = FakeModel(synth.NAMES[3:5])
    wr.get_sign_model = lambda: fake
    wr.set_recognizer(None)
    FRAMES[:] = [f for k in (3, 4) for f in synth.sign_frames(k, 3, frames=28, lead=4, tail=14)] + synth.sign_frames(0, 3, frames=0, lead=40, tail=0)
    with TestClient(srv.app) as c, c.websocket_connect("/ws/events") as tab, c.websocket_connect("/ws/capture") as phone:
        tab.send_text(json.dumps({"type": "conversation_start"}))
        while tab.receive_json().get("state") != "signing":
            pass
        for i in range(len(FRAMES)):
            phone.send_bytes(str(i).encode())
            time.sleep(1 / 30)
        got = {}
        while "sentence" not in got:
            m = tab.receive_json()
            got[m["type"]] = m
            assert not (m["type"] == "utterance" and m["status"] != "ok"), m
        tab.send_text(json.dumps({"type": "conversation_end"}))
    assert fake.calls == 2, fake.calls
    assert [w["word"] for w in got["utterance"]["words"]] == synth.NAMES[3:5]
    assert got["sentence"]["sentence"]


def test_agree_needs_same_word():
    ok = lambda w, c: {"status": "ok", "word": w, "confidence": c, "is_question": False}  # noqa: E731
    assert wr.agree_decide(ok("가", 0.9), ok("가", 0.8)) == ok("가", 0.8)
    assert wr.agree_decide(ok("가", 0.9), ok("나", 0.9))["status"] == "retry"
    assert wr.agree_decide(ok("가", 0.9), {"status": "retry", "confidence": 0.1})["status"] == "retry"


def test_templates_skip_sentences_and_never_answer_other():
    root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    synth.WORD_PARAMS[9] = (4.0, 0.5, 0.9)
    for s in range(3):
        for r in range(3):
            for k, w in [*enumerate(synth.NAMES), (9, OTHER), (0, "+".join(synth.NAMES[:2]))]:
                synth.write_capture(root / w / f"s{s + 1:02d}_{r + 1:02d}.npz", w,
                                    synth.sign_frames(k, s, np.random.default_rng(100 * s + 10 * r + k)), f"s{s + 1:02d}")
    words = bt.build(root, out, set())["words"]
    assert OTHER in words and not any("+" in w for w in words), words
    wr.set_recognizer(SimilarityRecognizer.load(out))
    assert wr.recognize_frames(synth.sign_frames(9, 3, np.random.default_rng(1)))["status"] == "retry"
    assert wr.recognize_frames(synth.sign_frames(1, 3, np.random.default_rng(1)))["word"] == synth.NAMES[1]


def test_labels_in_single_part_zip_with_times_on_data():
    d = Path(tempfile.mkdtemp())
    obj = {"data": [{"start": 1.0, "end": 2.0, "attributes": [{"name": "가"}]},
                    {"start": 2.5, "end": 3.0, "attributes": [{"name": "나"}]}]}
    with zipfile.ZipFile(d / "label.zip.part0", "w") as z:
        z.writestr("x_morpheme.json", json.dumps(obj))
    seqs, gaps = ar.sen_patterns(d)
    assert seqs == [["가", "나"]] and gaps.tolist() == [0.5]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
