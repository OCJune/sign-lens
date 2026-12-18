"""단어 인식 핵심 경로 테스트(합성 좌표). 실행: python model/test_word_recognition.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from model import build_templates as bt  # noqa: E402
from model import preprocess as pp  # noqa: E402
from model import synth  # noqa: E402
from model.live import frames_to_internal  # noqa: E402
from model.similarity import SimilarityRecognizer  # noqa: E402

SPEAKERS = ["s01", "s02", "s03", "s04"]


def make_dataset(root: Path, takes: int = 3) -> None:
    for si, sp in enumerate(SPEAKERS):
        for w, name in enumerate(synth.NAMES):
            for k in range(takes):
                rng = np.random.default_rng(1000 * si + 10 * w + k)
                frames = synth.sign_frames(w, si, rng, frames=26 + 4 * ((si + k) % 3))
                synth.write_capture(root / name / f"{sp}_{k + 1:02d}.npz", name, frames, sp)


def test_build_excludes_eval_speaker_and_recognizes_it():
    with tempfile.TemporaryDirectory() as d:
        data, out = Path(d) / "capture", Path(d) / "templates"
        make_dataset(data)
        r = bt.build(data, out, {"s04"}, max_per_word=4)
        assert "s04" not in r["speakers"] and r["excluded_speakers"] == ["s04"]
        assert all(n <= 4 for n in r["templates_per_word"].values())  # 단어당 기준 동작 수 제한
        assert r["loso"]["total"] > 0 and r["threshold"] > 0
        rec = SimilarityRecognizer.load(out)
        hits = 0
        for w, name in enumerate(synth.NAMES):  # 평가용 화자 s04만 맞혀 본다
            for k in range(3):
                frames = synth.sign_frames(w, 3, np.random.default_rng(7000 + 10 * w + k))
                res = rec.recognize(*frames_to_internal(frames))
                hits += res["status"] == "ok" and res["word"] == name
        assert hits >= 13, hits  # 15개 중. 합성 좌표라 실제 정확도가 아니다


def test_unknown_or_still_hand_is_not_guessed():
    with tempfile.TemporaryDirectory() as d:
        data, out = Path(d) / "capture", Path(d) / "templates"
        make_dataset(data)
        bt.build(data, out, {"s04"}, max_per_word=4)
        rec = SimilarityRecognizer.load(out)
        still = rec.recognize(*frames_to_internal(synth.sign_frames(-1, 3)))
        assert still["status"] == "retry" and still["word"] is None, still
        no_hand = synth.sign_frames(0, 3)
        for f in no_hand:
            f.right_hand_detected = False
        assert rec.recognize(*frames_to_internal(no_hand))["status"] == "retry"


def test_no_data_or_one_speaker_stops_with_message():
    with tempfile.TemporaryDirectory() as d:
        for case in ("none", "one"):
            data = Path(d) / case
            if case == "one":
                synth.write_capture(data / "등록" / "s01_01.npz", "등록", synth.sign_frames(1, 0), "s01")
            try:
                bt.build(data, Path(d) / "out", set())
            except SystemExit as e:
                assert "없다" in str(e) or "임계값" in str(e), e
            else:
                raise AssertionError("멈추지 않았다")


def test_preprocess_is_shared_and_fixed_length():
    xy, valid = frames_to_internal(synth.sign_frames(2, 1))
    a = pp.preprocess(xy, valid)
    assert a.shape == (pp.DEFAULT_CONFIG["num_frames"], pp.feature_dim())
    assert np.array_equal(a, pp.preprocess(xy, valid))


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("OK:", n)
