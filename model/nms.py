"""비수지 신호 판단: 얼굴 특징(preprocess_v2.Features.face)으로 문장 유형을 정한다.

- 의문: 눈썹 올림과 눈 뜬 정도가 각각 min_sec 이상, 두 조건이 min_sec 이상 겹침.
- 부정: 고개가 반대 방향으로 th_yaw 이상 두 번 움직이고, 그 전체 길이가 0.4~1.5초, 또는 부정어.
- 긍정: 고개가 위아래로 th_pitch 이상 두 번 움직이고 길이 조건을 만족.
- 얼굴이 충분히 보이지 않으면(검출 비율 < face_min_ratio) unknown. 의문사가 있으면 wh_question.
- 의문사(어디, 방법 등)가 있으면 의문을 wh_question으로 한다.
- 문장 유형 GRU가 있으면 규칙의 판단(맞는 유형 0.8, 나머지 0.2)과 확률을 평균한다.

기준값은 nms_config.json에서 읽는다. 기본값은 측정으로 정한 값이 아니다(임시 값).
이 파일은 torch 없이도 동작한다. GRU 분류기는 build_gru를 불러올 때만 torch를 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SENTENCE_TYPES = ("declarative", "yes_no_question", "wh_question", "negation", "affirmation")
QUESTION_TYPES = ("yes_no_question", "wh_question")
WH_WORDS = ("어디", "방법", "무엇", "언제", "누구", "왜", "몇", "얼마")
NEG_WORDS = ("아니다", "없다", "안", "못", "안되다", "말다")
N_FACE_FEAT = 10
F_BROW_L, F_BROW_R, F_EYE_L, F_EYE_R, F_PINCH, F_MOUTH, F_MOUTH_DOWN, F_YAW, F_PITCH, F_ROLL = range(N_FACE_FEAT)

DEFAULTS = {
    "th_brow": 0.15, "th_eye": 0.15, "th_yaw": 0.12, "th_pitch": 0.12,
    "min_sec": 0.3, "neg_min_sec": 0.4, "neg_max_sec": 1.5,
    "face_min_ratio": 0.7, "fps": 15.0, "rule_weight": 0.8,
}


def load_config(path=None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
    return cfg


def _has_run(mask: np.ndarray, n: int) -> bool:
    """연속으로 True인 칸이 n개 이상 있는가."""
    if n <= 0:
        return bool(mask.any())
    run = 0
    for v in mask:
        run = run + 1 if v else 0
        if run >= n:
            return True
    return False


def _excursions(x: np.ndarray, th: float) -> list[tuple[int, int, int]]:
    """|x|가 th 이상인 연속 구간의 (부호, 시작, 끝 미포함) 목록."""
    sign = np.where(x >= th, 1, np.where(x <= -th, -1, 0))
    out = []
    i = 0
    while i < len(sign):
        if sign[i] == 0:
            i += 1
            continue
        s, j = sign[i], i
        while j < len(sign) and sign[j] == s:
            j += 1
        out.append((int(s), i, j))
        i = j
    return out


def _shake(x: np.ndarray, th: float, fps: float, lo: float, hi: float) -> bool:
    """반대 방향 움직임 두 번이 길이 조건(lo~hi초) 안에 있으면 True."""
    exc = _excursions(x, th)
    for (s1, a1, _), (s2, _, b2) in zip(exc, exc[1:]):
        if s1 != s2 and lo <= (b2 - a1) / fps <= hi:
            return True
    return False


def _question(face: np.ndarray, ok: np.ndarray, cfg: dict) -> bool:
    n = int(np.ceil(cfg["min_sec"] * cfg["fps"]))
    brow = ((face[:, F_BROW_L] + face[:, F_BROW_R]) / 2 >= cfg["th_brow"]) & ok
    eye = ((face[:, F_EYE_L] + face[:, F_EYE_R]) / 2 >= cfg["th_eye"]) & ok
    return _has_run(brow, n) and _has_run(eye, n) and _has_run(brow & eye, n)


def apply_negation_word(words: list[str], sentence_type: str) -> list[str]:
    """부정 문장인데 부정어가 없으면 끝에 '아니다'를 붙인다."""
    words = list(words)
    if sentence_type == "negation" and not any(w in NEG_WORDS for w in words):
        words.append("아니다")
    return words


def rule_distribution(rule_type: str, weight: float) -> np.ndarray:
    p = np.full(len(SENTENCE_TYPES), (1 - weight) / (len(SENTENCE_TYPES) - 1))
    p[SENTENCE_TYPES.index(rule_type)] = weight
    return p


def analyze(face, face_ok, words, model=None, config: dict | None = None) -> dict:
    """{"sentence_type", "is_question": bool|None, "negation": bool|None}

    model(face, face_ok) -> 문장 유형 확률(길이 5). 없으면 규칙만 쓴다.
    """
    cfg = {**DEFAULTS, **(config or {})}
    face = np.asarray(face, np.float64).reshape(-1, N_FACE_FEAT)
    ok = np.asarray(face_ok, bool)
    words = list(words)
    wh = any(w in WH_WORDS for w in words)
    neg_word = any(w in NEG_WORDS for w in words)
    ratio = float(ok.mean()) if ok.size else 0.0

    if ratio < cfg["face_min_ratio"]:
        return {"sentence_type": "wh_question" if wh else "unknown",
                "is_question": True if wh else None,
                "negation": True if neg_word else None}

    q = _question(face, ok, cfg)
    n_fps = cfg["fps"]
    shake = _shake(np.where(ok, face[:, F_YAW], 0.0), cfg["th_yaw"], n_fps, cfg["neg_min_sec"], cfg["neg_max_sec"])
    nod = _shake(np.where(ok, face[:, F_PITCH], 0.0), cfg["th_pitch"], n_fps, cfg["neg_min_sec"], cfg["neg_max_sec"])
    negation = neg_word or shake

    if wh:
        rule_type = "wh_question"
    elif q:
        rule_type = "yes_no_question"
    elif negation:
        rule_type = "negation"
    elif nod:
        rule_type = "affirmation"
    else:
        rule_type = "declarative"

    final = rule_type
    if model is not None:
        probs = np.asarray(model(face, ok), np.float64).reshape(-1)
        probs = (probs + rule_distribution(rule_type, cfg["rule_weight"])) / 2
        final = SENTENCE_TYPES[int(probs.argmax())]
    return {
        "sentence_type": final,
        "is_question": final in QUESTION_TYPES,
        "negation": bool(neg_word or final == "negation"),
    }


# ---------------------------------------------------------------- 문장 유형 GRU (선택)

def build_gru(input_dim: int = N_FACE_FEAT + 1, hidden: int = 32, n_types: int = len(SENTENCE_TYPES)):  # 얼굴 10 + 양손 속도 크기 1
    import torch.nn as nn

    class SentenceGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_dim, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Linear(hidden * 2, n_types)

        def forward(self, x):  # x: (B, T, input_dim)
            out, _ = self.gru(x)
            return self.head(out.mean(dim=1))

    return SentenceGRU()


class GRUPredictor:
    """analyze의 model 인자로 쓴다. 양손 속도 크기(hand_speed, 프레임마다)를 얼굴 특징 뒤에 붙인다."""

    def __init__(self, net, hand_speed: np.ndarray):
        import torch

        self.net = net.eval()
        self.speed = np.asarray(hand_speed, np.float32).reshape(-1)
        self._torch = torch

    def __call__(self, face, face_ok):
        torch = self._torch
        T = len(face)
        speed = self.speed[:T] if len(self.speed) >= T else np.resize(self.speed, T)
        x = np.concatenate([np.asarray(face, np.float32), speed[:, None]], axis=1)
        with torch.no_grad():
            logits = self.net(torch.from_numpy(x[None]))
            return torch.softmax(logits, dim=-1)[0].numpy()


def save_gru(net, path) -> None:
    import torch

    torch.save(net.state_dict(), path)


def load_gru(path):
    import torch

    net = build_gru()
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net


__all__ = ["SENTENCE_TYPES", "analyze", "apply_negation_word", "load_config", "build_gru",
           "GRUPredictor", "save_gru", "load_gru", "DEFAULTS"]
