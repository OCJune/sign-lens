"""단어 인식 진입점. 실제 모델과 임시 구현이 같은 함수 뒤에 있다."""
import os

_MOCK_WORDS = ["장애인", "등록", "방법", "서류", "어디"]
_next = 0


def mock_enabled() -> bool:
    return os.getenv("SIGNLENS_MOCK", "1") == "1"


def recognize(frame_count: int, force_retry: bool = False) -> dict:
    """한 단어 구간의 인식 결과를 돌려준다.

    형식: {"status", "word", "confidence", "is_question"} (CLAUDE.md 참고)
    frame_count는 구간에서 받은 프레임 수다. 임시 구현은 값을 쓰지 않는다.
    """
    global _next
    if not mock_enabled():
        raise NotImplementedError("실제 단어 인식은 아직 없다. SIGNLENS_MOCK=1로 실행한다.")
    if force_retry:
        return {"status": "retry", "word": None, "confidence": 0.2, "is_question": False}
    word = _MOCK_WORDS[_next % len(_MOCK_WORDS)]
    _next += 1
    return {"status": "ok", "word": word, "confidence": 0.91, "is_question": True}
