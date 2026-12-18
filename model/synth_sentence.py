"""문장 합성과 증강. 학습용 시퀀스를 만든다. AI 허브 좌표를 쓰므로 노트북 안에서만 돌린다.

- pick_words: SEN(문장 라벨)의 단어 순서에서 클래스에 있는 단어 2~5개를 고른다. SEN에 쓸 문장이 없으면 무작위 순서.
- compose: 단어 클립을 이어 붙인다. 단어 사이는 4~8프레임 선형 보간(전환), SEN 간격이 pause_sec 이상이면 멈춤을 넣는다.
  프레임마다 상태 라벨(0 수어, 1 전환, 2 멈춤)과 단어 구간을 만든다. 최대 max_frames 프레임.
- augment_seq: 시간 배율, 재표본화, 회전, 크기, 이동, 잡음, 한 손 전체 미검출, 프레임 삭제, 좌우 반전.
  라벨은 프레임 번호를 따라 같이 움직인다.
- motion_runs: 움직이는 프레임 구간(멈춤 규칙 보조). 짧은 구간은 버린다.
"""
from __future__ import annotations

import numpy as np

from model.preprocess_v2 import BODY, FACE, FPS, HAND_L, HAND_R, K, Seq, resample

STATE_SIGN, STATE_TRANSITION, STATE_PAUSE = 0, 1, 2
BODY_LR = [0, 2, 1, 4, 3, 6, 5]
FACE_LR = [3, 4, 5, 0, 1, 2, 10, 11, 12, 13, 6, 7, 8, 9, 14, 16, 15, 17, 18]  # 좌우 교환(자기 자신과 짝이 되는 순열)

AUG = dict(
    speed=(0.8, 1.25), fps=(8.0, 15.0), rot_deg=10.0, scale=0.10, shift_px=10.0, noise_px=1.0,
    hand_drop=0.2, frame_drop=0.1, frame_drop_rate=0.1, mirror=0.5,
)


def pick_words(sen_seqs, classes, rng: np.random.Generator, k_min: int = 2, k_max: int = 5) -> list[str]:
    classes = set(classes)
    usable = [[w for w in s if w in classes] for s in sen_seqs]
    usable = [u for u in usable if len(u) >= 2]
    if usable:
        seq = usable[int(rng.integers(len(usable)))]
        k = int(rng.integers(min(k_min, len(seq)), min(k_max, len(seq)) + 1))
        start = int(rng.integers(0, len(seq) - k + 1))
        return seq[start:start + k]
    pool = sorted(classes)
    k = int(rng.integers(k_min, k_max + 1))
    return [pool[int(rng.integers(len(pool)))] for _ in range(k)]


def motion_runs(moving, t, min_run_sec: float = 0.2) -> list[tuple[int, int]]:
    """움직이는 프레임(True) 연속 구간의 (시작, 끝 미포함) 목록. min_run_sec보다 짧은 구간은 버린다."""
    moving = np.asarray(moving, bool)
    t = np.asarray(t, np.float64)
    out = []
    i = 0
    while i < len(moving):
        if not moving[i]:
            i += 1
            continue
        j = i
        while j < len(moving) and moving[j]:
            j += 1
        dur = float(t[j - 1] - t[i]) if j - 1 > i else 0.0
        if dur >= min_run_sec or j - i >= 2:
            out.append((i, j))
        i = j
    return out


def compose(clips: dict, words, gaps, rng: np.random.Generator, max_frames: int = 300,
            pause_sec: float = 0.6, trans=(4, 8)):
    """단어 클립을 이어 붙인다. 반환: {"seq", "state", "segments", "words"} 또는 None(구간이 2개 미만)."""
    gaps = np.asarray(gaps, np.float64).reshape(-1)
    pts_l, valid_l, state_l, segs = [], [], [], []
    total = 0
    prev = None  # (마지막 위치, 마지막 검출)
    for w in words:
        pool = clips[w]
        clip, _ = resample(pool[int(rng.integers(len(pool)))])
        n_clip = len(clip.t)
        n_tr = 0 if prev is None else int(rng.integers(trans[0], trans[1] + 1))
        g = float(gaps[int(rng.integers(len(gaps)))]) if (prev is not None and len(gaps)) else 0.0
        n_pause = int(round(g * FPS)) if g >= pause_sec else 0
        need = n_tr + n_pause + n_clip
        if total + need > max_frames:
            break
        if prev is not None:
            a_pts, a_valid = prev
            b_pts, b_valid = clip.pts[0], clip.valid[0]
            alpha = np.linspace(0, 1, n_tr + 2)[1:-1]
            tp = a_pts[None] + (b_pts - a_pts)[None] * alpha[:, None, None]
            tv = np.broadcast_to(a_valid & b_valid, (n_tr, K))
            pts_l.append(tp.astype(np.float32)); valid_l.append(np.array(tv))
            state_l += [STATE_TRANSITION] * n_tr
            if n_pause:
                pts_l.append(np.repeat(b_pts[None], n_pause, axis=0).astype(np.float32))
                valid_l.append(np.repeat(b_valid[None], n_pause, axis=0))
                state_l += [STATE_PAUSE] * n_pause
        start = total + n_tr + n_pause
        pts_l.append(clip.pts.astype(np.float32)); valid_l.append(clip.valid.astype(bool))
        state_l += [STATE_SIGN] * n_clip
        segs.append((start, start + n_clip, w))
        total += need
        prev = (clip.pts[-1], clip.valid[-1])
    if len(segs) < 2:
        return None
    pts = np.concatenate(pts_l)
    valid = np.concatenate(valid_l)
    t = (np.arange(len(pts)) / FPS).astype(np.float32)
    return {"seq": Seq(pts, valid, t), "state": np.asarray(state_l, np.int64),
            "segments": segs, "words": [s[2] for s in segs]}


def _mirror(pts: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """좌우 반전. 몸, 얼굴, 손의 왼쪽과 오른쪽을 바꾸고 x를 뒤집는다. 두 번 하면 원래대로 돌아온다."""
    c = float(pts[valid][:, 0].mean()) if valid.any() else 0.0
    out_p = np.zeros_like(pts)
    out_v = np.zeros_like(valid)
    out_p[:, BODY] = pts[:, BODY][:, BODY_LR]
    out_v[:, BODY] = valid[:, BODY][:, BODY_LR]
    out_p[:, FACE] = pts[:, FACE][:, FACE_LR]
    out_v[:, FACE] = valid[:, FACE][:, FACE_LR]
    out_p[:, HAND_L], out_p[:, HAND_R] = pts[:, HAND_R], pts[:, HAND_L]
    out_v[:, HAND_L], out_v[:, HAND_R] = valid[:, HAND_R], valid[:, HAND_L]
    out_p[..., 0] = np.where(out_v, 2 * c - out_p[..., 0], 0.0)
    return out_p.astype(np.float32), out_v


def augment_seq(seq: Seq, rng: np.random.Generator, labels=None, cfg: dict | None = None):
    """증강한 Seq와 라벨을 돌려준다. labels가 없으면 None."""
    cfg = {**AUG, **(cfg or {})}
    t = seq.t * rng.uniform(*cfg["speed"])
    s2 = Seq(seq.pts, seq.valid, t.astype(np.float32))
    s3, ridx = resample(s2, rng.uniform(*cfg["fps"]))
    lab = None if labels is None else np.asarray(labels)[ridx]
    pts, valid = s3.pts.copy(), s3.valid.copy()
    if rng.random() < cfg["mirror"]:
        pts, valid = _mirror(pts, valid)
    if valid.any():
        c = pts[valid].mean(axis=0)
        th = np.deg2rad(rng.uniform(-cfg["rot_deg"], cfg["rot_deg"]))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
        sc = rng.uniform(1 - cfg["scale"], 1 + cfg["scale"])
        shift = rng.uniform(-cfg["shift_px"], cfg["shift_px"], 2).astype(np.float32)
        pts = ((pts - c) @ R.T) * sc + c + shift
    pts = pts + rng.normal(0, cfg["noise_px"], pts.shape).astype(np.float32)
    pts[~valid] = 0.0
    if rng.random() < cfg["hand_drop"]:
        slot = HAND_L if rng.random() < 0.5 else HAND_R
        valid[:, slot] = False
        pts[:, slot] = 0.0
    if rng.random() < cfg["frame_drop"]:
        keep = rng.random(len(pts)) >= cfg["frame_drop_rate"]
        keep[0] = keep[-1] = True
        pts, valid, t2 = pts[keep], valid[keep], s3.t[keep]
        lab = None if lab is None else lab[keep]
    else:
        t2 = s3.t
    return Seq(pts.astype(np.float32), valid.astype(bool), t2.astype(np.float32)), lab
