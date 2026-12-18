"""실제 단어 인식 진입점(좌표 → 단어). SIGNLENS_MOCK=0일 때 서버가 쓴다.

기준 동작(models/templates/)이 없으면 FileNotFoundError를 낸다. 호출하는 쪽이 retry로 바꾼다.
"""
from __future__ import annotations

import threading

from model.landmarks import FrameLandmarks
from model.live import frames_to_internal
from model.similarity import SimilarityRecognizer, retry_result

_recognizer: SimilarityRecognizer | None = None
_lock = threading.Lock()


def get_recognizer() -> SimilarityRecognizer:
    """기준 동작을 처음 쓸 때 읽는다. 테스트에서는 set_recognizer로 바꿔 끼운다."""
    global _recognizer
    with _lock:
        if _recognizer is None:
            _recognizer = SimilarityRecognizer.load()
        return _recognizer


def set_recognizer(rec: SimilarityRecognizer | None) -> None:
    global _recognizer
    with _lock:
        _recognizer = rec


def recognize_frames(frames: list[FrameLandmarks]) -> dict:
    """한 단어 구간의 좌표를 인식한다. 손이 없거나 너무 멀면 추측하지 않고 retry."""
    if not frames:
        return retry_result(0.0)
    xy, valid = frames_to_internal(frames)
    return get_recognizer().recognize(xy, valid)
