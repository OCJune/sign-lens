"""synth_sentence 테스트. 합성 좌표만 쓴다."""
import numpy as np

from model import synth_sentence as ss
from model.preprocess_v2 import K, Seq


def clip(T, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(100, 300, (T, K, 2)).astype(np.float32)
    valid = np.ones((T, K), bool)
    t = (np.arange(T) / 15).astype(np.float32)
    return Seq(pts, valid, t)


def test_pick_words_takes_sen_order_and_only_class_words():
    rng = np.random.default_rng(0)
    sen = [["교통카드", "기타단어", "충전", "방법"], ["어디"]]
    for _ in range(20):
        words = ss.pick_words(sen, ["교통카드", "충전", "방법", "어디"], rng)
        assert 2 <= len(words) <= 5
        assert all(w in {"교통카드", "충전", "방법", "어디"} for w in words)
        seq_words = ["교통카드", "충전", "방법"]
        assert words == seq_words[:len(words)] or words == seq_words[1:1 + len(words)] or words == seq_words[len(seq_words) - len(words):]


def test_pick_words_falls_back_to_random_order_without_sen():
    rng = np.random.default_rng(1)
    words = ss.pick_words([], ["충전", "어디", "방법"], rng)
    assert 2 <= len(words) <= 5 and set(words) <= {"충전", "어디", "방법"}


def test_compose_segments_match_words_and_states():
    rng = np.random.default_rng(2)
    clips = {"충전": [clip(20, 1)], "어디": [clip(25, 2)], "방법": [clip(18, 3)]}
    out = ss.compose(clips, ["충전", "어디", "방법"], gaps=[0.1], rng=rng)
    assert out["words"] == ["충전", "어디", "방법"]
    assert len(out["segments"]) == 3
    assert set(np.unique(out["state"])) <= {0, 1, 2}
    assert len(out["state"]) == len(out["seq"].t)
    for s, e, w in out["segments"]:
        assert (out["state"][s:e] == ss.STATE_SIGN).all()


def test_long_gap_inserts_pause_frames():
    rng = np.random.default_rng(3)
    clips = {"충전": [clip(20, 1)], "어디": [clip(20, 2)]}
    out = ss.compose(clips, ["충전", "어디"], gaps=[1.0], rng=rng)
    assert (out["state"] == ss.STATE_PAUSE).sum() >= int(round(1.0 * 15))


def test_short_gap_has_no_pause():
    rng = np.random.default_rng(4)
    clips = {"충전": [clip(20, 1)], "어디": [clip(20, 2)]}
    out = ss.compose(clips, ["충전", "어디"], gaps=[0.2], rng=rng)
    assert (out["state"] == ss.STATE_PAUSE).sum() == 0
    assert (out["state"] == ss.STATE_TRANSITION).sum() >= 4


def test_300_frame_limit_drops_words_that_do_not_fit():
    rng = np.random.default_rng(5)
    clips = {"충전": [clip(120, 1)], "어디": [clip(120, 2)], "방법": [clip(120, 3)]}
    out = ss.compose(clips, ["충전", "어디", "방법"], gaps=[0.0], rng=rng, max_frames=300)
    assert len(out["seq"].t) <= 300
    assert out["words"] == ["충전", "어디"]


def test_too_short_sentence_returns_none():
    rng = np.random.default_rng(6)
    clips = {"충전": [clip(200, 1)], "어디": [clip(200, 2)]}
    assert ss.compose(clips, ["충전", "어디"], gaps=[0.0], rng=rng, max_frames=300) is None


def test_augment_keeps_labels_aligned():
    rng = np.random.default_rng(7)
    s = clip(30)
    labels = np.arange(30)
    for _ in range(20):
        seq, lab = ss.augment_seq(s, rng, labels=labels)
        assert len(lab) == len(seq.t) == len(seq.pts)
        assert seq.pts.shape[1:] == (K, 2)


def test_mirror_twice_restores_points():
    rng = np.random.default_rng(8)
    pts = rng.uniform(0, 300, (5, K, 2)).astype(np.float32)
    valid = rng.random((5, K)) > 0.2
    pts[~valid] = 0
    p1, v1 = ss._mirror(pts, valid)
    p2, v2 = ss._mirror(p1, v1)
    np.testing.assert_allclose(p2[valid], pts[valid], atol=1e-3)
    assert (v2 == valid).all()


def test_motion_runs_drop_short_bursts():
    t = np.arange(20) / 15
    moving = np.zeros(20, bool)
    moving[2:10] = True      # 0.5초 정도
    moving[14] = True        # 한 프레임짜리
    runs = ss.motion_runs(moving, t, min_run_sec=0.2)
    assert runs == [(2, 10)]
