"""SignLens 좌표 전처리. 학습, 추론, 대안 경로(유사도)가 모두 이 파일을 import한다.

내부 형식
  xy    (T, K, 2) float, 픽셀 단위(y는 아래로 증가)
  valid (T, K)    bool, 키포인트 검출 여부
  K = 49 = 몸 7(코, 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목) + 왼손 21 + 오른손 21
  좌/우는 사람 기준(해부학적 왼쪽, 오른쪽)이다.

특징: preprocess() -> (num_frames, K*3) float32 = [정규화 좌표 K*2, 검출 여부 K]
AI 허브 데이터를 외부로 내보내거나 GitHub에 올리지 않는다(이 파일에는 데이터가 없다).
"""
import json
import numpy as np

VERSION = 1
BODY_NAMES = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
N_BODY, N_HAND = 7, 21
K = N_BODY + 2 * N_HAND
NOSE, L_SH, R_SH = 0, 1, 2
L_HAND = slice(N_BODY, N_BODY + N_HAND)
R_HAND = slice(N_BODY + N_HAND, K)
KEYPOINT_NAMES = BODY_NAMES + [f"l_hand_{i}" for i in range(N_HAND)] + [f"r_hand_{i}" for i in range(N_HAND)]

# MediaPipe 몸 번호(코 0, 왼쪽 어깨 11, 오른쪽 어깨 12, 왼팔꿈치 13, 오른팔꿈치 14, 왼손목 15, 오른손목 16) -> 위 BODY_NAMES 순서
MP_POSE_IDX = [0, 11, 12, 13, 14, 15, 16]
MIN_VISIBILITY = 0.3   # 촬영 도구 몸 좌표의 visibility가 이보다 낮으면 미검출로 본다

DEFAULT_CONFIG = {
    "version": VERSION, "num_frames": 32, "trim_idle": True, "trim_margin": 2,
    "min_shoulder_px": 5.0, "clip": 10.0, "conf_threshold": 0.7,
}


class PreprocessError(ValueError):
    """전처리를 할 수 없는 입력. reason: empty, bad_shape, no_hands, no_nose, no_shoulders, shoulder_too_narrow"""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return {**DEFAULT_CONFIG, **json.load(f)}


def feature_dim():
    return K * 3


def _fill_nearest(values, ok):
    """ok가 False인 프레임의 값을 가장 가까운 ok 프레임의 값으로 채운다. ok가 하나도 없으면 None."""
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    pos = np.arange(len(ok))
    return values[idx[np.abs(pos[:, None] - idx[None, :]).argmin(axis=1)]]


def preprocess(xy, valid, config=None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    xy = np.asarray(xy, np.float32)
    valid = np.asarray(valid, bool)
    if xy.ndim != 3 or xy.shape[1:] != (K, 2) or valid.shape != xy.shape[:2]:
        raise PreprocessError("bad_shape")
    if xy.shape[0] == 0:
        raise PreprocessError("empty")
    valid = valid & np.isfinite(xy).all(axis=-1)
    xy = np.where(valid[..., None], xy, 0.0).astype(np.float32)

    # 1) 손이 보이는 구간만 남긴다(앞뒤 대기 프레임 제거). 손이 한 프레임도 없으면 단어를 말한 것이 아니므로 실패.
    hands = valid[:, L_HAND].any(axis=1) | valid[:, R_HAND].any(axis=1)
    if not hands.any():
        raise PreprocessError("no_hands")
    if cfg["trim_idle"]:
        on = np.flatnonzero(hands)
        lo = max(0, int(on[0]) - int(cfg["trim_margin"]))
        hi = min(len(hands), int(on[-1]) + int(cfg["trim_margin"]) + 1)
        xy, valid = xy[lo:hi], valid[lo:hi]
    T = xy.shape[0]

    # 2) 코를 원점으로: 코가 안 보인 프레임은 가장 가까운 프레임의 코 위치를 쓴다. 코가 한 번도 없으면 실패.
    nose = _fill_nearest(xy[:, NOSE, :], valid[:, NOSE])
    if nose is None:
        raise PreprocessError("no_nose")

    # 3) 어깨너비로 나누기: 두 어깨가 모두 보인 프레임들의 어깨너비 중앙값을 영상 전체의 척도로 쓴다(프레임마다 바꾸면 떨린다).
    #    어깨가 한 번도 안 보이거나 너비가 min_shoulder_px보다 작으면(0 근처) 나누지 않고 실패한다.
    both = valid[:, L_SH] & valid[:, R_SH]
    if not both.any():
        raise PreprocessError("no_shoulders")
    scale = float(np.median(np.linalg.norm(xy[both, L_SH] - xy[both, R_SH], axis=1)))
    if not scale >= cfg["min_shoulder_px"]:
        raise PreprocessError("shoulder_too_narrow")
    norm = np.clip((xy - nose[:, None, :]) / scale, -cfg["clip"], cfg["clip"]).astype(np.float32)
    norm[~valid] = 0.0   # 미검출 점은 0이지만, 아래에서 검출 여부를 특징으로 따로 붙인다.

    # 4) 고정 프레임 수로 맞추기: 가장 가까운 프레임을 고른다(보간하지 않으므로 미검출 점이 섞이지 않는다).
    n = int(cfg["num_frames"])
    idx = np.round(np.linspace(0, T - 1, n)).astype(int)
    return np.concatenate([norm[idx].reshape(n, -1), valid[idx].astype(np.float32)], axis=1)


def capture_to_internal(pose, left_hand, right_hand, pose_ok, hand_ok, img_w, img_h, mirrored):
    """촬영 도구(MediaPipe) 좌표 -> 내부 형식 (xy, valid, info).

    - MediaPipe 좌표(0~1)에 이미지 너비/높이를 곱해 비율을 되돌린다.
    - mirrored=True(촬영 때 좌우 반전)이면 x를 다시 뒤집어 AI 허브(반전 없음으로 가정)와 같은 방향으로 맞춘다.
    - 좌/우: 정면 촬영을 가정하고 사람의 왼쪽 어깨가 화면 오른쪽(x가 큼)에 오도록 맞춘다. 라벨이 거꾸로면 몸 전체를 바꾼다.
      손은 라벨을 믿지 않고 몸의 손목 위치와 가까운 쪽(여러 프레임 다수결)으로 좌우를 정한다.
    TODO(사용자): 실제 촬영 영상으로 좌우가 AI 허브와 같은 쪽인지 검증할 것(CLAUDE.md).
    """
    pose = np.asarray(pose, np.float32)
    T = pose.shape[0]
    wh = np.array([img_w, img_h], np.float32)
    body = pose[:, MP_POSE_IDX, :2] * wh
    body_ok = np.asarray(pose_ok, bool)[:, None] & (pose[:, MP_POSE_IDX, 3] >= MIN_VISIBILITY)
    hand_ok = np.asarray(hand_ok, bool)
    hands = [np.asarray(left_hand, np.float32)[:, :, :2] * wh, np.asarray(right_hand, np.float32)[:, :, :2] * wh]
    hok = [np.repeat(hand_ok[:, i:i + 1], N_HAND, axis=1) for i in (0, 1)]
    if mirrored:
        body[..., 0] = img_w - body[..., 0]
        for h in hands:
            h[..., 0] = img_w - h[..., 0]

    swapped = False
    both = body_ok[:, L_SH] & body_ok[:, R_SH]
    if both.any() and np.median(body[both, L_SH, 0] - body[both, R_SH, 0]) < 0:   # 왼어깨가 화면 왼쪽 = 라벨이 거꾸로
        order = [0, 2, 1, 4, 3, 6, 5]
        body, body_ok, swapped = body[:, order], body_ok[:, order], True

    vote = 0
    for i in (0, 1):   # i=0: 라벨이 왼손인 손
        ok = hok[i][:, 0] & body_ok[:, 5] & body_ok[:, 6]
        if ok.any():
            same = np.linalg.norm(hands[i][ok, 0] - body[ok, 5 + i], axis=1)
            other = np.linalg.norm(hands[i][ok, 0] - body[ok, 6 - i], axis=1)
            vote += int((same < other).sum()) - int((same > other).sum())
    hand_swapped = vote < 0
    if hand_swapped:
        hands, hok = hands[::-1], hok[::-1]

    xy = np.zeros((T, K, 2), np.float32)
    valid = np.zeros((T, K), bool)
    xy[:, :N_BODY], valid[:, :N_BODY] = body, body_ok
    xy[:, L_HAND], valid[:, L_HAND] = hands[0], hok[0]
    xy[:, R_HAND], valid[:, R_HAND] = hands[1], hok[1]
    xy[~valid] = 0
    return xy, valid, {"body_swapped": swapped, "hands_swapped": hand_swapped}


def load_capture_npz(path):
    """촬영 도구 .npz(CLAUDE.md의 좌표 저장 파일 형식) -> (xy, valid, meta)"""
    with np.load(path, allow_pickle=False) as z:
        xy, valid, info = capture_to_internal(z["pose"], z["left_hand"], z["right_hand"], z["pose_ok"], z["hand_ok"],
                                              int(z["img_w"]), int(z["img_h"]), bool(z["mirrored"]))
        meta = {"word": str(z["word"]), "speaker": str(z["speaker"]), "is_question": bool(z["is_question"]),
                "mirrored": bool(z["mirrored"]), "fps": float(z["fps"]), **info}
    return xy, valid, meta
