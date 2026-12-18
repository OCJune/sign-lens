"""단어·문장 인식용 전처리 v2. 학습과 추론이 이 파일의 같은 함수를 쓴다.

기존 model/preprocess.py(v1, DTW용)는 바꾸지 않는다. 이 파일은 Conformer 모델과 비수지(nms) 특징용이다.

점 배치(K = 68, x·y만 쓰고 z는 버린다)
  0~6   몸: 코, 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목
  7~27  왼손 21점 (손목 = 7)
  28~48 오른손 21점 (손목 = 28)
  49~67 얼굴 19점 (OpenPose 68 번호는 OP_FACE_IDX, MediaPipe 478 번호는 MP_FACE_IDX)

입력 단위: from_openpose는 픽셀, from_mediapipe는 0~1 값에 이미지 크기를 곱해 픽셀로 되돌린다.
이후 특징은 코 원점, 어깨너비로 나눈 값이라 단위에 상관없다.

미검출: 좌표는 0으로 두고 검출 여부(valid)를 따로 보관한다. 0 좌표만 보고 판단하지 않는다.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

FPS = 15.0
N_BODY, N_HAND, N_FACE = 7, 21, 19
K = N_BODY + 2 * N_HAND + N_FACE  # 68
BODY = slice(0, N_BODY)
HAND_L = slice(N_BODY, N_BODY + N_HAND)
HAND_R = slice(N_BODY + N_HAND, N_BODY + 2 * N_HAND)
FACE = slice(N_BODY + 2 * N_HAND, K)
N_FLAGS = N_BODY + 2 * N_HAND  # 검출 여부를 붙이는 몸과 손 점 수(49)
L_WRIST_BODY, R_WRIST_BODY = 5, 6

# AI 허브(OpenPose BODY_25) 번호 -> 위 몸 순서. 번호는 OpenPose 기준 추정이며 확정은 노트북 검증 셀에서 한다.
OP_BODY_IDX = [0, 5, 2, 6, 3, 7, 4]
# AI 허브(OpenPose 68) 얼굴 번호 -> 위 얼굴 순서(19점). 상수표는 팀 합의된 대응표다.
OP_FACE_IDX = [21, 19, 17, 22, 24, 26, 36, 38, 39, 41, 42, 44, 45, 47, 30, 54, 48, 51, 57]
# MediaPipe 몸(Pose) 번호와 MediaPipe 얼굴(478) 번호
MP_POSE_IDX = [0, 11, 12, 13, 14, 15, 16]
MP_FACE_IDX = [107, 105, 70, 336, 334, 300, 33, 158, 133, 144, 362, 385, 263, 380, 1, 291, 61, 0, 17]

OP_MIN_CONF = 0.1
MP_MIN_VIS = 0.3
MAX_FRAMES = 64          # 단어 입력 최대 프레임 수. 넘으면 균등 추출
TRIM_MARGIN = 2          # 손이 보이는 구간 앞뒤로 남기는 프레임 수
MIN_SHOULDER_PX = 5.0
FACE_KEY = [0, 3, 6, 8, 10, 12, 14, 17, 18]  # 얼굴 특징을 쓸 수 있는지 보는 핵심 점(눈썹, 눈, 코, 입)
N_FACE_FEAT = 10
HAND_DIM = 2 * N_HAND + 1 + 2  # 손목 기준 좌표 42 + 손목-9번 거리 1 + 손목 위치 2
# 몸 14 + 왼손 45 + 오른손 45 + 속도 18(몸 14 + 손목 4) + 검출 여부 49
FEAT_DIM = 2 * N_BODY + 2 * HAND_DIM + (2 * N_BODY + 4) + N_FLAGS  # 171


class PreprocessError(ValueError):
    """전처리를 할 수 없는 입력. reason: empty, no_hands, no_shoulders, shoulder_too_narrow"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Seq(NamedTuple):
    pts: np.ndarray    # (T, K, 2) float32, 픽셀
    valid: np.ndarray  # (T, K) bool
    t: np.ndarray      # (T,) float32, 초


class Features(NamedTuple):
    hands_body: np.ndarray  # (T, FEAT_DIM) float32
    face: np.ndarray        # (T, 10) float32, 발화 안 하위 20% 값을 뺀 얼굴 특징
    face_ok: np.ndarray     # (T,) bool
    mask: np.ndarray        # (T,) bool, 실제 프레임은 True(배치할 때 패딩은 False)
    labels: np.ndarray | None  # 입력 라벨을 같이 재표본화한 값(없으면 None)
    fps: float              # 특징 프레임의 실제 초당 프레임 수(최대 길이를 넘겨 뽑았으면 낮아진다)


# ---------------------------------------------------------------- 입력 변환

def from_openpose(frame_json) -> tuple[np.ndarray, np.ndarray]:
    """OpenPose 스타일 JSON 한 장 → (pts (K,2), valid (K,)). 사람이 없으면 전부 미검출."""
    pts = np.zeros((K, 2), np.float32)
    valid = np.zeros(K, bool)
    people = frame_json.get("people") if isinstance(frame_json, dict) else None
    if isinstance(people, list):
        people = people[0] if people else None
    if not isinstance(people, dict):
        return pts, valid
    specs = (
        (BODY, "pose_keypoints_2d", OP_BODY_IDX),
        (HAND_L, "hand_left_keypoints_2d", list(range(N_HAND))),
        (HAND_R, "hand_right_keypoints_2d", list(range(N_HAND))),
        (FACE, "face_keypoints_2d", OP_FACE_IDX),
    )
    for sl, key, idx in specs:
        arr = np.asarray(people.get(key) or [], np.float32)
        if arr.size == 0 or arr.size % 3:
            continue
        arr = arr.reshape(-1, 3)
        for dst, src in enumerate(idx):
            if src >= len(arr):
                continue
            x, y, c = arr[src]
            if c <= OP_MIN_CONF or (x == 0 and y == 0):
                continue
            pts[sl.start + dst] = (x, y)
            valid[sl.start + dst] = True
    return pts, valid


def openpose_sequence(frame_jsons: Sequence, times: Sequence[float]) -> Seq:
    if len(frame_jsons) == 0:
        raise PreprocessError("empty")
    rows = [from_openpose(j) for j in frame_jsons]
    pts = np.stack([p for p, _ in rows]).astype(np.float32)
    valid = np.stack([v for _, v in rows])
    return _finalize(pts, valid, times)


def from_mediapipe(frames: Sequence, times: Sequence[float], mirrored: bool = False) -> Seq:
    """FrameLandmarks 목록 → Seq. mirrored=True이면 촬영 때 좌우 반전된 것이므로 x를 뒤집어 되돌린다.

    몸의 왼쪽/오른쪽 라벨은 그대로 쓴다. 손의 왼쪽/오른쪽은 _assign_hands가 손목 거리로 다시 정한다.
    """
    if len(frames) == 0:
        raise PreprocessError("empty")
    T = len(frames)
    pts = np.zeros((T, K, 2), np.float32)
    valid = np.zeros((T, K), bool)
    for i, f in enumerate(frames):
        wh = np.array([f.width, f.height], np.float32)
        if f.pose_detected:
            pts[i, BODY] = f.pose[MP_POSE_IDX, :2] * wh
            valid[i, BODY] = f.pose_visibility[MP_POSE_IDX] >= MP_MIN_VIS
        if f.left_hand_detected:
            pts[i, HAND_L] = f.left_hand[:, :2] * wh
            valid[i, HAND_L] = True
        if f.right_hand_detected:
            pts[i, HAND_R] = f.right_hand[:, :2] * wh
            valid[i, HAND_R] = True
        if f.face_detected:
            pts[i, FACE] = f.face[MP_FACE_IDX, :2] * wh
            valid[i, FACE] = True
        if mirrored:
            pts[i, :, 0] = np.where(valid[i], f.width - pts[i, :, 0], 0.0)
    return _finalize(pts, valid, times)


def _finalize(pts: np.ndarray, valid: np.ndarray, times: Sequence[float]) -> Seq:
    t = np.asarray(times, np.float32).ravel()
    if len(t) != len(pts):
        raise ValueError("시각 배열과 프레임 수가 다르다")
    order = np.argsort(t, kind="stable")
    pts, valid, t = pts[order].copy(), valid[order].copy(), t[order]
    pts[~valid] = 0.0
    _assign_hands(pts, valid)
    return Seq(pts.astype(np.float32), valid.astype(bool), t)


def _assign_hands(pts: np.ndarray, valid: np.ndarray) -> None:
    """프레임마다 손을 몸의 손목에 가까운 쪽으로 다시 정한다(왼손 슬롯 = 몸 왼손목 쪽). 제자리에서 바꾼다.

    몸 손목 두 개가 모두 보이지 않는 프레임은 라벨 순서를 그대로 둔다.
    """
    def d(p, q):
        return float(np.linalg.norm(p - q))

    for i in range(len(pts)):
        if not (valid[i, L_WRIST_BODY] and valid[i, R_WRIST_BODY]):
            continue
        lw, rw = pts[i, L_WRIST_BODY], pts[i, R_WRIST_BODY]
        a_ok, b_ok = bool(valid[i, HAND_L.start]), bool(valid[i, HAND_R.start])
        a, b = pts[i, HAND_L.start], pts[i, HAND_R.start]
        if a_ok and b_ok:
            do = d(a, rw) + d(b, lw) < d(a, lw) + d(b, rw)
        elif a_ok:
            do = d(a, rw) < d(a, lw)
        elif b_ok:
            do = d(b, lw) < d(b, rw)
        else:
            continue
        if do:
            pts[i, HAND_L], pts[i, HAND_R] = pts[i, HAND_R].copy(), pts[i, HAND_L].copy()
            valid[i, HAND_L], valid[i, HAND_R] = valid[i, HAND_R].copy(), valid[i, HAND_L].copy()


# ---------------------------------------------------------------- 시간과 길이

def _nearest_index(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    n = len(t)
    if n == 1:
        return np.zeros(len(q), int)
    j = np.clip(np.searchsorted(t, q), 1, n - 1)
    left, right = t[j - 1], t[j]
    return np.where(q - left <= right - q, j - 1, j)


def resample(seq: Seq, fps: float = FPS) -> tuple[Seq, np.ndarray]:
    """시각 배열 기준으로 fps에 맞춰 가장 가까운 프레임을 고른다. (재표본화된 Seq, 원래 프레임 번호)"""
    if len(seq.t) == 0:
        raise PreprocessError("empty")
    t0, t1 = float(seq.t[0]), float(seq.t[-1])
    n = max(1, int(np.floor((t1 - t0) * fps + 1e-6)) + 1)
    q = t0 + np.arange(n) / fps
    idx = _nearest_index(seq.t, q)
    return Seq(seq.pts[idx], seq.valid[idx], q.astype(np.float32)), idx


def _trim_range(valid: np.ndarray, margin: int, max_len: int) -> tuple[np.ndarray, int]:
    hands = valid[:, HAND_L].any(axis=1) | valid[:, HAND_R].any(axis=1)
    on = np.flatnonzero(hands)
    if on.size == 0:
        raise PreprocessError("no_hands")
    lo = max(0, int(on[0]) - margin)
    hi = min(len(hands), int(on[-1]) + margin + 1)
    raw = np.arange(lo, hi)
    if len(raw) > max_len:
        pick = np.round(np.linspace(0, len(raw) - 1, max_len)).astype(int)
        return raw[pick], len(raw)
    return raw, len(raw)


# ---------------------------------------------------------------- 특징

def _fill_nearest(values: np.ndarray, ok: np.ndarray) -> np.ndarray | None:
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    pos = np.arange(len(ok))
    nearest = idx[np.abs(pos[:, None] - idx[None, :]).argmin(axis=1)]
    return values[nearest]


def _origin_scale(pts: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """원점(코, 없으면 어깨 중앙)과 척도(영상 전체 어깨너비 중앙값)."""
    sh = valid[:, 1] & valid[:, 2]
    if not sh.any():
        raise PreprocessError("no_shoulders")
    scale = float(np.median(np.linalg.norm(pts[sh, 1] - pts[sh, 2], axis=1)))
    if not scale >= MIN_SHOULDER_PX:
        raise PreprocessError("shoulder_too_narrow")
    origin = _fill_nearest(pts[:, 0], valid[:, 0])
    if origin is None:
        origin = _fill_nearest((pts[:, 1] + pts[:, 2]) / 2, sh)
    return origin.astype(np.float32), scale


def _hand_block(pts, valid, sl: slice, origin, scale) -> tuple[np.ndarray, np.ndarray]:
    """손 한 개: 손목 기준 좌표(21x2), 손목-9번 거리, 손목 위치(코 원점). 미검출이면 0.
    반환: (특징 (T, HAND_DIM), 손목 위치 (T, 2))"""
    T = len(pts)
    h, hv = pts[:, sl], valid[:, sl]
    det = hv[:, 0]
    wrist = h[:, 0]
    rel = np.where(hv[..., None], (h - wrist[:, None, :]) / scale, 0.0).reshape(T, -1)
    rel[~det] = 0.0
    dist = np.where(hv[:, 0] & hv[:, 9], np.linalg.norm(h[:, 9] - h[:, 0], axis=1) / scale, 0.0)
    gw = np.where(det[:, None], (wrist - origin) / scale, 0.0)
    feat = np.concatenate([rel, dist[:, None], gw], axis=1).astype(np.float32)
    return feat, gw.astype(np.float32)


def _hands_body(pts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    origin, scale = _origin_scale(pts, valid)
    T = len(pts)
    body = np.where(valid[:, BODY, None], (pts[:, BODY] - origin[:, None, :]) / scale, 0.0).reshape(T, -1)
    hl, gl = _hand_block(pts, valid, HAND_L, origin, scale)
    hr, gr = _hand_block(pts, valid, HAND_R, origin, scale)
    src = np.concatenate([body, gl, gr], axis=1).astype(np.float32)  # 속도를 낼 위치 값 18개
    vel = np.zeros_like(src)
    vel[1:] = src[1:] - src[:-1]
    flags = valid[:, :N_FLAGS].astype(np.float32)
    out = np.concatenate([body, hl, hr, vel, flags], axis=1).astype(np.float32)
    assert out.shape[1] == FEAT_DIM
    return out


def _face_feats(pts: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """얼굴 특징 10개(눈 사이 거리로 나눔). 얼굴 점 번호는 FACE 안의 순서(위 OP_FACE_IDX 순서)다.

    0 눈썹 올림 왼, 1 눈썹 올림 오른, 2 눈 뜬 정도 왼, 3 눈 뜬 정도 오른, 4 눈썹 모음(클수록 모음),
    5 입 벌림, 6 입꼬리 내림(클수록 내려감), 7 yaw(코가 한쪽으로), 8 pitch(코가 위아래), 9 roll(눈 사이 기울기)
    """
    T = len(pts)
    f = pts[:, FACE]
    ok = valid[:, FACE][:, FACE_KEY].all(axis=1)
    Rc = (f[:, 6] + f[:, 8]) / 2
    Lc = (f[:, 10] + f[:, 12]) / 2
    iod = np.linalg.norm(Lc - Rc, axis=1)
    ok &= iod > 1e-3
    iod = np.where(iod > 1e-3, iod, 1.0)
    mid = (Lc + Rc) / 2
    raw = np.stack([
        (f[:, 11, 1] - f[:, 4, 1]) / iod,
        (f[:, 7, 1] - f[:, 1, 1]) / iod,
        (f[:, 13, 1] - f[:, 11, 1]) / iod,
        (f[:, 9, 1] - f[:, 7, 1]) / iod,
        -np.linalg.norm(f[:, 0] - f[:, 3], axis=1) / iod,
        (f[:, 18, 1] - f[:, 17, 1]) / iod,
        ((f[:, 15, 1] + f[:, 16, 1]) / 2 - f[:, 17, 1]) / iod,
        (f[:, 14, 0] - mid[:, 0]) / iod,
        (f[:, 14, 1] - mid[:, 1]) / iod,
        np.arctan2(Lc[:, 1] - Rc[:, 1], Lc[:, 0] - Rc[:, 0]),
    ], axis=1).astype(np.float64)
    out = np.zeros((T, N_FACE_FEAT), np.float32)
    if not ok.any():
        return out, ok
    base = np.percentile(raw[ok], 20, axis=0)  # 발화 안에서 하위 20%를 기준값으로 뺀다
    out[ok] = raw[ok] - base
    return out, ok


def extract(seq: Seq, labels=None, max_len: int = MAX_FRAMES, fps: float = FPS) -> Features:
    """학습과 추론이 같이 쓰는 함수. 재표본화 → 손 구간 + 앞뒤 2프레임 → 최대 길이 → 특징."""
    rs, ridx = resample(seq, fps)
    lab_r = None if labels is None else np.asarray(labels)[ridx]
    keep, raw_len = _trim_range(rs.valid, TRIM_MARGIN, max_len)
    pts, valid = rs.pts[keep], rs.valid[keep]
    hb = _hands_body(pts, valid)
    face, face_ok = _face_feats(pts, valid)
    eff = fps if len(keep) == raw_len else fps * (len(keep) - 1) / max(raw_len - 1, 1)
    return Features(hb, face, face_ok, np.ones(len(keep), bool),
                    None if lab_r is None else lab_r[keep], float(eff))
