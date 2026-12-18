"""단어별 기준 동작과의 거리로 단어를 인식한다(DTW). torch와 AI 허브 데이터 없이 numpy만 쓴다.

기준 동작(templates.npz)은 model/build_templates.py가 data/capture의 촬영 좌표로 만든다.
결과 형식은 앱의 단어 인식 결과와 같다.
  {"status": "ok", "word": "충전", "confidence": 0.91, "is_question": False}
  {"status": "retry", "word": None, "confidence": 0.2, "is_question": False}
is_question은 눈썹과 고개 판단이 아직 없어 항상 False다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from model import preprocess as pp

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "models" / "templates"


def artifact_dir() -> Path:
    """기준 동작 폴더(models/, 커밋 금지). SIGNLENS_TEMPLATE_DIR로 바꿀 수 있다."""
    return Path(os.getenv("SIGNLENS_TEMPLATE_DIR") or DEFAULT_ARTIFACT_DIR)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """두 시퀀스 (T, D)의 DTW 거리. 경로 길이로 나눈 값."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def retry_result(confidence: float = 0.0) -> dict:
    return {"status": "retry", "word": None, "confidence": round(float(confidence), 4), "is_question": False}


def rank(distances: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(distances.items(), key=lambda kv: kv[1])


OTHER = "기타"  # 시연 단어가 아닌 동작. 기준 동작에는 두지만 결과로 내보내지 않는다


class SimilarityRecognizer:
    """templates: {단어: (개수, T, D) 배열}. 한 단어에 기준 동작이 많을수록 응답이 느려진다."""

    def __init__(self, templates: dict[str, np.ndarray], threshold: float, margin_ratio: float = 0.95,
                 config: dict | None = None, typical_seconds: float = 1.2):
        if not templates:
            raise ValueError("기준 동작이 없다")
        self.templates = templates
        self.words = list(templates)
        self.threshold = float(threshold)
        self.margin_ratio = float(margin_ratio)
        self.config = {**pp.DEFAULT_CONFIG, **(config or {})}
        self.conf_threshold = float(self.config["conf_threshold"])
        self.typical_seconds = float(typical_seconds)  # 한 단어의 보통 길이(촬영 기준). 겹치는 창의 길이에 쓴다

    @classmethod
    def load(cls, folder: str | Path | None = None) -> "SimilarityRecognizer":
        folder = Path(folder) if folder else artifact_dir()
        cfg_path = folder / "similarity_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"기준 동작이 없다: {folder}. python -m model.build_templates --exclude-speaker s04 로 만든다")
        sc = json.loads(cfg_path.read_text(encoding="utf-8"))
        config = pp.load_config(folder / "preprocess_config.json")
        with np.load(folder / "templates.npz", allow_pickle=False) as z:
            templates = {w: z[f"t{i}"] for i, w in enumerate(sc["words"])}
        return cls(templates, sc["threshold"], sc.get("margin_ratio", 0.95), config, sc.get("typical_seconds", 1.2))

    def features(self, xy: np.ndarray, valid: np.ndarray) -> np.ndarray:
        return pp.preprocess(xy, valid, self.config)

    def distances(self, feat: np.ndarray) -> dict[str, float]:
        return {w: min(dtw_distance(feat, t) for t in ts) for w, ts in self.templates.items()}

    def decide(self, distances: dict[str, float]) -> dict:
        """거리 → 결과. 너무 멀거나 둘째와 비슷하면 추측하지 않고 retry."""
        ranked = rank(distances)
        best_w, best_d = ranked[0]
        second_d = ranked[1][1] if len(ranked) > 1 else np.inf
        # 거리 0 -> 1.0, 임계값 -> conf_threshold. 임계값을 넘으면 그 아래로 내려간다.
        conf = max(0.0, self.conf_threshold + (1 - self.conf_threshold) * (1 - best_d / self.threshold))
        too_far = best_d > self.threshold
        ambiguous = len(ranked) > 1 and best_d / (second_d + 1e-9) > self.margin_ratio
        if too_far or ambiguous or best_w == OTHER:  # "기타"에 가장 가까우면 시연 단어가 아니다
            return retry_result(min(conf, self.conf_threshold - 1e-4))
        return {"status": "ok", "word": best_w, "confidence": round(float(conf), 4), "is_question": False}

    def recognize(self, xy: np.ndarray, valid: np.ndarray) -> dict:
        try:
            feat = self.features(xy, valid)
        except pp.PreprocessError:
            return retry_result(0.0)  # 손이나 어깨를 못 찾으면 추측하지 않는다
        return self.decide(self.distances(feat))
