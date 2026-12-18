"""멈춤 없이 이어지는 동작을 겹치는 창으로 훑어 단어 배열로 만든다(SIGNLENS_SEGMENT=window).

1. 문장 구간의 좌표를 시간 기준 창(길이 두 가지, 일정 간격)으로 자르고 창마다 단어를 인식한다.
2. 기준 동작과 멀거나 둘째 후보와 비슷한 창은 "없음"으로 버린다(추측하지 않는다).
3. 이어진 같은 단어의 창들은 하나로 합친다. 서로 다른 단어의 창이 많이 겹치면 거리가 가까운 쪽만 남긴다.
창 길이는 기준 동작의 보통 길이(typical_seconds)에서 정한다. 비율과 간격은 측정으로 정한 값이 아닌 임시 값이다.
"""
from __future__ import annotations

import numpy as np

from model import preprocess as pp
from model.landmarks import FrameLandmarks
from model.live import frames_to_internal
from model.similarity import SimilarityRecognizer

SCALES = (0.85, 1.0, 1.15)
STRIDE_SECONDS = 0.2
MIN_WINDOW_FRAMES = 6
MIN_HAND_RATIO = 0.5
OVERLAP_DROP = 0.5


def window_candidates(rec: SimilarityRecognizer, xy, valid, times: np.ndarray) -> list[dict]:
    hands = valid[:, pp.L_HAND].any(axis=1) | valid[:, pp.R_HAND].any(axis=1)
    out = []
    for scale in SCALES:
        length = rec.typical_seconds * scale
        t = float(times[0])
        while t + length * 0.6 <= times[-1]:
            lo, hi = np.searchsorted(times, [t, t + length])
            t += STRIDE_SECONDS
            if hi - lo < MIN_WINDOW_FRAMES or hands[lo:hi].mean() < MIN_HAND_RATIO:
                continue
            try:
                feat = rec.features(xy[lo:hi], valid[lo:hi])
            except pp.PreprocessError:
                continue
            dist = rec.distances(feat)
            res = rec.decide(dist)
            if res["status"] == "ok":  # 멀거나 모호한 창은 없음으로 버린다
                out.append({"word": res["word"], "lo": int(lo), "hi": int(hi), "d": dist[res["word"]],
                            "confidence": res["confidence"]})
    return out


def merge_runs(cands: list[dict]) -> list[dict]:
    """이어지거나 겹치는 같은 단어의 창을 하나로 합친다(거리는 가장 가까운 것)."""
    runs: list[dict] = []
    for c in sorted(cands, key=lambda c: (c["lo"], c["hi"])):
        last = runs[-1] if runs else None
        if last and last["word"] == c["word"] and c["lo"] <= last["hi"]:
            last["hi"] = max(last["hi"], c["hi"])
            if c["d"] < last["d"]:
                last["d"], last["confidence"] = c["d"], c["confidence"]
        else:
            runs.append(dict(c))
    return runs


def resolve_overlaps(runs: list[dict]) -> list[dict]:
    """서로 다른 단어가 많이 겹치면 거리가 가까운 쪽만 남긴다."""
    keep: list[dict] = []
    for r in sorted(runs, key=lambda r: r["d"]):
        clash = False
        for k in keep:
            inter = min(r["hi"], k["hi"]) - max(r["lo"], k["lo"])
            if inter > OVERLAP_DROP * min(r["hi"] - r["lo"], k["hi"] - k["lo"]):
                clash = True
                break
        if not clash:
            keep.append(r)
    return sorted(keep, key=lambda r: r["lo"])


def recognize_windows(rec: SimilarityRecognizer, frames: list[FrameLandmarks], times: list[float]) -> dict:
    """문장 구간의 좌표와 도착 시각 → {"status", "words": [{"word", "confidence"}], "is_question"}."""
    if len(frames) < MIN_WINDOW_FRAMES or len(frames) != len(times):
        return {"status": "retry", "words": [], "is_question": False}
    xy, valid = frames_to_internal(frames)
    runs = resolve_overlaps(merge_runs(window_candidates(rec, xy, valid, np.asarray(times, float))))
    if not runs:
        return {"status": "retry", "words": [], "is_question": False}
    return {"status": "ok", "is_question": False,
            "words": [{"word": r["word"], "confidence": r["confidence"]} for r in runs]}
