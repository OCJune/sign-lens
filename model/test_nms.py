"""nms 테스트. 얼굴 특징 배열만 쓴다(실제 얼굴, 영상 없음)."""
import numpy as np

from model import nms

FPS = 15.0


def face(T=30, brow=0.0, eye=0.0, yaw=None, pitch=None):
    f = np.zeros((T, nms.N_FACE_FEAT))
    f[:, nms.F_BROW_L] = f[:, nms.F_BROW_R] = brow
    f[:, nms.F_EYE_L] = f[:, nms.F_EYE_R] = eye
    if yaw is not None:
        f[:, nms.F_YAW] = yaw
    if pitch is not None:
        f[:, nms.F_PITCH] = pitch
    return f


def ok_all(T=30):
    return np.ones(T, bool)


def test_question_needs_brow_and_eyes_together_for_0_3s():
    f = face(brow=0.3, eye=0.3)  # 전 구간 올라감
    r = nms.analyze(f, ok_all(), ["장애인", "등록"])
    assert r["sentence_type"] == "yes_no_question" and r["is_question"] is True


def test_brow_only_is_not_a_question():
    f = face(brow=0.3, eye=0.0)
    r = nms.analyze(f, ok_all(), ["등록"])
    assert r["sentence_type"] == "declarative" and r["is_question"] is False


def test_short_question_below_0_3s_is_not_detected():
    f = face(T=30)
    f[10:13, nms.F_BROW_L] = f[10:13, nms.F_BROW_R] = 0.3  # 0.2초
    f[10:13, nms.F_EYE_L] = f[10:13, nms.F_EYE_R] = 0.3
    r = nms.analyze(f, ok_all(), ["등록"])
    assert r["is_question"] is False


def test_head_shake_means_negation():
    yaw = np.zeros(30)
    yaw[3:9] = 0.3    # 0.4초
    yaw[9:15] = -0.3  # 0.4초, 반대 방향
    r = nms.analyze(face(yaw=yaw), ok_all(), ["등록"])
    assert r["sentence_type"] == "negation" and r["negation"] is True


def test_head_shake_too_slow_is_not_negation():
    yaw = np.zeros(60)
    yaw[2:20] = 0.3    # 약 1.2초
    yaw[40:58] = -0.3  # 두 번째 움직임이 너무 멀어 전체가 1.5초를 넘는다
    r = nms.analyze(face(T=60, yaw=yaw), ok_all(60), ["등록"], config={"neg_max_sec": 1.0})
    assert r["sentence_type"] != "negation"


def test_negation_word_alone_sets_negation_flag():
    r = nms.analyze(face(), ok_all(), ["장애인", "안"])
    assert r["negation"] is True


def test_low_face_ratio_is_unknown():
    ok = np.zeros(30, bool)
    ok[:10] = True  # 33%만 보인다
    r = nms.analyze(face(brow=0.3, eye=0.3), ok, ["등록"])
    assert r["sentence_type"] == "unknown" and r["is_question"] is None


def test_wh_word_helps_when_face_is_missing():
    ok = np.zeros(30, bool)
    r = nms.analyze(face(), ok, ["서류", "어디"])
    assert r["sentence_type"] == "wh_question" and r["is_question"] is True


def test_wh_word_overrides_face_when_face_is_visible():
    r = nms.analyze(face(), ok_all(), ["방법"])
    assert r["sentence_type"] == "wh_question" and r["is_question"] is True


def test_negation_word_is_appended_only_for_negation_type():
    assert nms.apply_negation_word(["장애인", "등록"], "negation") == ["장애인", "등록", "아니다"]
    assert nms.apply_negation_word(["장애인", "안"], "negation") == ["장애인", "안"]
    assert nms.apply_negation_word(["장애인"], "declarative") == ["장애인"]


def test_model_average_can_change_the_rule_type():
    class FakeModel:
        def __call__(self, face, ok):
            return np.array([0.0, 0.0, 0.0, 0.0, 1.0])  # affirmation 확신

    r = nms.analyze(face(), ok_all(), ["등록"], model=FakeModel())
    # 규칙 declarative 0.8 -> 평균 0.4, affirmation 1.0 -> 평균 0.525
    assert r["sentence_type"] == "affirmation"
    assert r["is_question"] is False


def test_config_file_is_optional(tmp_path):
    cfg = nms.load_config(tmp_path / "missing.json")
    assert cfg["th_brow"] == nms.DEFAULTS["th_brow"]
    (tmp_path / "c.json").write_text('{"th_brow": 0.2, "unknown": 1}', encoding="utf-8")
    assert nms.load_config(tmp_path / "c.json")["th_brow"] == 0.2
