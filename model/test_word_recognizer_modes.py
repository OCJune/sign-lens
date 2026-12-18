"""단어 인식 모드 테스트. torch 없이 동작하는 판정 규칙과 대체(fallback)만 본다."""
import numpy as np
import pytest

from model import word_recognizer as wr
from model.landmarks import FrameLandmarks

CLASSES = ["충전", "방법", "기타"]


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(wr, "_sign_model", None)
    monkeypatch.setattr(wr, "_sign_error", None)
    monkeypatch.setattr(wr, "_warned", False)
    monkeypatch.delenv("SIGNLENS_RECOGNIZER", raising=False)


def test_default_mode_is_dtw_and_unknown_values_fall_back(monkeypatch):
    assert wr.recognizer_mode() == "dtw"
    monkeypatch.setenv("SIGNLENS_RECOGNIZER", "bogus")
    assert wr.recognizer_mode() == "dtw"
    monkeypatch.setenv("SIGNLENS_RECOGNIZER", " Ensemble ")
    assert wr.recognizer_mode() == "ensemble"


def test_dtw_mode_uses_the_existing_recognizer(monkeypatch):
    monkeypatch.setattr(wr, "recognize_frames", lambda frames: {"status": "ok", "word": "충전", "confidence": 0.8, "is_question": False})
    assert wr.recognize_word([FrameLandmarks(width=8, height=8)], [0.0])["word"] == "충전"


def test_missing_model_falls_back_to_dtw_with_one_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIGNLENS_RECOGNIZER", "model")
    monkeypatch.setenv("SIGNLENS_SIGN_MODEL_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(wr, "recognize_frames", lambda frames: {"status": "ok", "word": "방법", "confidence": 0.9, "is_question": False})
    frames = [FrameLandmarks(width=8, height=8)]
    assert wr.recognize_word(frames, [0.0])["word"] == "방법"
    assert wr.recognize_word(frames, [0.0])["word"] == "방법"
    out = capsys.readouterr().out
    assert out.count("DTW로 대신합니다") == 1


def test_judge_rejects_low_probability_and_small_margin():
    assert wr.judge_probs([0.6, 0.3, 0.1], CLASSES, "기타", 0.7, 0.2)["status"] == "retry"
    close = wr.judge_probs([0.8, 0.75, 0.0], CLASSES, "기타", 0.7, 0.2)
    assert close["status"] == "retry"  # 1등과 2등이 너무 가깝다
    sure = wr.judge_probs([0.9, 0.05, 0.05], CLASSES, "기타", 0.7, 0.2)
    assert sure == {"status": "ok", "word": "충전", "confidence": 0.9, "is_question": False}


def test_other_class_is_always_retry():
    r = wr.judge_probs([0.05, 0.05, 0.9], CLASSES, "기타", 0.7, 0.2)
    assert r["status"] == "retry" and r["word"] is None


def test_ensemble_uses_model_when_it_is_ok():
    judged = {"status": "ok", "word": "방법", "confidence": 0.9, "is_question": False}
    dtw = {"status": "ok", "word": "충전", "confidence": 0.8, "is_question": False}
    assert wr.ensemble_decide(judged, dtw, "충전", True)["word"] == "방법"


def test_ensemble_agreement_rule():
    judged = {"status": "retry", "word": None, "confidence": 0.4, "is_question": False}
    dtw_ok = {"status": "ok", "word": "충전", "confidence": 0.8, "is_question": False}
    assert wr.ensemble_decide(judged, dtw_ok, "충전", True)["word"] == "충전"       # 합의
    assert wr.ensemble_decide(judged, dtw_ok, "방법", True)["status"] == "retry"    # 서로 다른 단어
    assert wr.ensemble_decide(judged, dtw_ok, "충전", False)["status"] == "retry"   # 대표 임베딩이 기준 미달
    dtw_retry = {"status": "retry", "word": None, "confidence": 0.1, "is_question": False}
    assert wr.ensemble_decide(judged, dtw_retry, "충전", True)["status"] == "retry"


def test_pause_cut_needs_sustained_pause_probability():
    p = np.zeros((30, 3))
    p[:, 0] = 1.0
    p[5:20, 0], p[5:20, 2] = 0.0, 1.0  # 1초 동안 멈춤
    assert wr.pause_cut(p, fps=15.0, pause_prob=0.5, pause_sec=0.6) is True
    q = np.zeros((30, 3))
    q[:, 0] = 1.0
    q[5:10, 0], q[5:10, 2] = 0.0, 1.0  # 0.33초
    assert wr.pause_cut(q, fps=15.0, pause_prob=0.5, pause_sec=0.6) is False


def test_preload_is_a_no_op_in_dtw_mode(monkeypatch):
    monkeypatch.setattr(wr, "get_sign_model", lambda: pytest.fail("dtw 모드에서 모델을 읽으면 안 된다"))
    wr.preload_sign_model()
