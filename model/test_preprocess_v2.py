"""preprocess_v2 테스트. 합성 좌표만 쓴다(실제 영상, AI 허브 데이터 없음).

실행: python -m pytest model/test_preprocess_v2.py
"""
import numpy as np
import pytest

from model import preprocess_v2 as p2
from model.landmarks import FrameLandmarks

W, H = 640, 480
BODY_TRUTH = np.array([[320, 150], [360, 220], [280, 220], [370, 300], [270, 300], [380, 360], [260, 360]], np.float32)
FACE_TRUTH = np.array([
    [305, 120], [295, 118], [285, 120], [335, 120], [345, 118], [355, 120],   # 눈썹 (0~5)
    [290, 140], [300, 136], [310, 140], [300, 144],                           # 오른눈 (6~9)
    [330, 140], [340, 136], [350, 140], [340, 144],                           # 왼눈 (10~13)
    [320, 160], [335, 180], [305, 180], [320, 175], [320, 185],               # 코, 입꼬리, 입술 (14~18)
], np.float32)


def truth(t, hands=(True, True), brow=0.0, eye=0.0, mouth=0.0, nose_dx=0.0, sway=None):
    """한 프레임의 정답 좌표(픽셀). 손목은 몸의 손목과 같은 자리에서 움직인다."""
    body = BODY_TRUTH.copy()
    phase = 0.0 if sway is None else sway
    motion = np.array([12 * np.sin(2 * np.pi * t / 30 + phase), -6 * np.cos(2 * np.pi * t / 30)], np.float32)
    body[5] = body[5] + motion
    body[6] = body[6] - motion
    face = FACE_TRUTH.copy()
    face[[0, 1, 2, 3, 4, 5], 1] -= brow
    face[[9, 13], 1] += eye
    face[18, 1] += mouth
    face[14, 0] += nose_dx  # 코끝만 옆으로 움직이면 고개가 돌아간 것이다
    lh = np.stack([body[5] + [(k % 5) * 3, (k // 5) * 3] for k in range(21)]).astype(np.float32)
    rh = np.stack([body[6] + [(k % 5) * 3, (k // 5) * 3] for k in range(21)]).astype(np.float32)
    return dict(body=body, face=face, lh=lh, rh=rh, lh_det=hands[0], rh_det=hands[1])


def op_json(tr):
    pose25 = np.zeros((25, 3), np.float32)
    for k, idx in enumerate(p2.OP_BODY_IDX):
        pose25[idx] = [tr["body"][k, 0], tr["body"][k, 1], 0.9]
    face70 = np.zeros((70, 3), np.float32)
    for k, idx in enumerate(p2.OP_FACE_IDX):
        face70[idx] = [tr["face"][k, 0], tr["face"][k, 1], 0.9]
    lh = np.zeros((21, 3), np.float32)
    rh = np.zeros((21, 3), np.float32)
    if tr["lh_det"]:
        lh[:, :2], lh[:, 2] = tr["lh"], 0.9
    if tr["rh_det"]:
        rh[:, :2], rh[:, 2] = tr["rh"], 0.9
    return {"people": [{"pose_keypoints_2d": pose25.ravel().tolist(),
                        "hand_left_keypoints_2d": lh.ravel().tolist(),
                        "hand_right_keypoints_2d": rh.ravel().tolist(),
                        "face_keypoints_2d": face70.ravel().tolist()}]}


def mp_frame(tr, mirrored=False, swap_labels=False, shoulders=True):
    f = FrameLandmarks(width=W, height=H)
    wh = np.array([W, H], np.float32)
    pose = np.zeros((33, 3), np.float32)
    vis = np.zeros(33, np.float32)
    for k, idx in enumerate(p2.MP_POSE_IDX):
        pose[idx, :2] = tr["body"][k] / wh
        vis[idx] = 0.0 if (not shoulders and k in (1, 2)) else 1.0
    f.pose, f.pose_visibility, f.pose_detected = pose, vis, True
    face = np.zeros((478, 3), np.float32)
    face[p2.MP_FACE_IDX, :2] = tr["face"] / wh
    f.face, f.face_detected = face, True
    lh, rh = np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32)
    if tr["lh_det"]:
        lh[:, :2] = tr["lh"] / wh
    if tr["rh_det"]:
        rh[:, :2] = tr["rh"] / wh
    f.left_hand, f.right_hand = lh, rh
    f.left_hand_detected, f.right_hand_detected = tr["lh_det"], tr["rh_det"]
    if swap_labels:
        f.left_hand, f.right_hand = f.right_hand, f.left_hand
        f.left_hand_detected, f.right_hand_detected = f.right_hand_detected, f.left_hand_detected
    if mirrored:
        for arr in (f.pose, f.left_hand, f.right_hand, f.face):
            arr[..., 0] = np.where(arr[..., 0] != 0, 1 - arr[..., 0], 0)
    return f


def clip_truth(T=30, **kw):
    return [truth(t, **kw) for t in range(T)]


# ---------------------------------------------------------------- 같은 동작이면 같은 특징

def test_openpose_and_mediapipe_give_same_features():
    trs = clip_truth(30, brow=6, mouth=8)
    op = p2.openpose_sequence([op_json(t) for t in trs], [i / 30 for i in range(30)])
    mp = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 30 for i in range(30)])
    a, b = p2.extract(op), p2.extract(mp)
    assert a.hands_body.shape == b.hands_body.shape == (len(a.hands_body), p2.FEAT_DIM)
    np.testing.assert_allclose(a.hands_body, b.hands_body, atol=1e-2)
    np.testing.assert_allclose(a.face, b.face, atol=1e-2)
    assert (a.face_ok == b.face_ok).all()


def test_hands_are_reassigned_by_wrist_distance():
    trs = clip_truth(20)
    normal = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(20)])
    swapped = p2.from_mediapipe([mp_frame(t, swap_labels=True) for t in trs], [i / 15 for i in range(20)])
    np.testing.assert_allclose(normal.pts, swapped.pts, atol=1e-3)
    # 왼손 슬롯은 몸 왼손목(5번) 쪽에 있다
    d = np.linalg.norm(swapped.pts[:, p2.HAND_L.start] - swapped.pts[:, p2.L_WRIST_BODY], axis=1)
    assert (d < 1.0).all()


def test_mirrored_capture_is_flipped_back():
    trs = clip_truth(20, sway=0.4)
    plain = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(20)])
    mirror = p2.from_mediapipe([mp_frame(t, mirrored=True) for t in trs], [i / 15 for i in range(20)], mirrored=True)
    np.testing.assert_allclose(plain.pts, mirror.pts, atol=1e-2)


def test_missing_hand_is_flagged_not_zero_filled_silently():
    trs = clip_truth(20, hands=(True, False))
    seq = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(20)])
    feats = p2.extract(seq)
    flags = feats.hands_body[:, -p2.N_FLAGS:]
    assert flags[:, p2.HAND_L.start].all()                     # 왼손 손목 검출
    assert not flags[:, p2.HAND_R.start].any()                 # 오른손은 미검출로 표시
    assert not feats.hands_body[:, p2.N_BODY * 2 + p2.HAND_DIM:p2.N_BODY * 2 + 2 * p2.HAND_DIM].any()


# ---------------------------------------------------------------- 시간 재표본화

def test_irregular_times_resample_to_nearest_frame():
    t = np.array([0.0, 0.03, 0.10, 0.20, 0.31, 0.50, 0.55], np.float32)
    pts = np.zeros((len(t), p2.K, 2), np.float32)
    pts[:, 0, 0] = np.arange(len(t))
    valid = np.ones((len(t), p2.K), bool)
    rs, idx = p2.resample(p2.Seq(pts, valid, t))
    assert np.allclose(np.diff(rs.t), 1 / 15, atol=1e-5)
    for k, q in enumerate(rs.t):
        expected = int(np.argmin(np.abs(t - q)))
        assert rs.pts[k, 0, 0] == expected == idx[k]


def test_trim_keeps_two_frames_around_hand_motion():
    trs = [truth(t, hands=(False, False)) if not (10 <= t < 20) else truth(t) for t in range(40)]
    seq = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(40)])
    feats = p2.extract(seq)
    assert feats.hands_body.shape[0] == (20 - 10) + 2 * p2.TRIM_MARGIN


def test_long_clip_is_capped_to_64_frames_and_rate_is_lowered():
    trs = clip_truth(200)
    seq = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(200)])
    feats = p2.extract(seq)
    assert feats.hands_body.shape[0] == p2.MAX_FRAMES
    assert feats.fps < p2.FPS
    assert feats.mask.all()


def test_labels_follow_resampling_and_trim():
    trs = [truth(t, hands=(False, False)) if not (5 <= t < 15) else truth(t) for t in range(25)]
    seq = p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(25)])
    labels = np.arange(25)
    feats = p2.extract(seq, labels=labels)
    assert feats.labels.tolist() == list(range(5 - p2.TRIM_MARGIN, 15 + p2.TRIM_MARGIN))


# ---------------------------------------------------------------- 얼굴 특징 부호

def _face_clip(**kw):
    trs = [truth(t, **kw.get("per", {}).get(t, {})) for t in range(30)]
    return p2.extract(p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(30)]))


def test_brow_raise_is_positive_only_when_raised():
    per = {t: dict(brow=8) for t in range(10, 20)}
    f = _face_clip(per=per)
    assert f.face[12, 0] > 0.1 and f.face[12, 1] > 0.1
    assert abs(f.face[2, 0]) < 1e-3


def test_eye_open_and_mouth_open_signs():
    f = _face_clip(per={t: dict(eye=4, mouth=10) for t in range(10, 20)})
    assert f.face[12, 2] > 0.05 and f.face[12, 3] > 0.05
    assert f.face[12, 5] > 0.1
    assert abs(f.face[2, 5]) < 1e-3


def test_yaw_sign_follows_nose_direction():
    f = _face_clip(per={t: dict(nose_dx=6) for t in range(10, 20)})
    assert f.face[12, 7] > 0.05
    assert abs(f.face[2, 7]) < 1e-3


def test_face_baseline_is_20th_percentile():
    # 대부분의 프레임이 가만히 있으면 기준값이 0 근처다
    f = _face_clip(per={t: dict(brow=8) for t in range(0, 6)})
    assert abs(np.median(f.face[:, 0])) < 1e-3


# ---------------------------------------------------------------- 오류 이유

def _reason(fn):
    try:
        fn()
    except p2.PreprocessError as e:
        return e.reason
    return None


def test_error_reasons():
    assert _reason(lambda: p2.from_mediapipe([], [])) == "empty"
    assert _reason(lambda: p2.openpose_sequence([], [])) == "empty"

    no_hand = [truth(t, hands=(False, False)) for t in range(20)]
    seq = p2.from_mediapipe([mp_frame(t) for t in no_hand], [i / 15 for i in range(20)])
    assert _reason(lambda: p2.extract(seq)) == "no_hands"

    no_sh = [mp_frame(truth(t), shoulders=False) for t in range(20)]
    seq = p2.from_mediapipe(no_sh, [i / 15 for i in range(20)])
    assert _reason(lambda: p2.extract(seq)) == "no_shoulders"

    narrow = [truth(t) for t in range(20)]
    for tr in narrow:
        tr["body"][2] = tr["body"][1] + [2, 0]
    seq = p2.from_mediapipe([mp_frame(t) for t in narrow], [i / 15 for i in range(20)])
    assert _reason(lambda: p2.extract(seq)) == "shoulder_too_narrow"


def test_feature_dim_constant():
    assert p2.FEAT_DIM == 171
    trs = clip_truth(12)
    f = p2.extract(p2.from_mediapipe([mp_frame(t) for t in trs], [i / 15 for i in range(12)]))
    assert f.hands_body.shape[1] == 171
    assert f.face.shape[1] == 10
