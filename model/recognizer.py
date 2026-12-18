"""단어 인식 진입점. 실제 모델과 임시 구현이 같은 함수 뒤에 있다."""
import os

_MOCK_WORDS = ["교통카드", "충전", "방법", "엘리베이터", "어디"]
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


_MOCK_SENTENCES = [["교통카드", "충전", "방법"], ["엘리베이터", "어디"]]
_next_sentence = 0


def recognize_utterance(frame_count: int) -> dict:
    """한 문장 구간의 인식 결과를 돌려준다. 대화 모드(SIGNLENS_INPUT_MODE=conversation)용.

    형식: {"status", "words": [{"word", "confidence"}], "is_question"} (CLAUDE.md 참고)
    실패하면 status는 "retry", words는 []. 임시 구현은 프레임이 없으면 retry,
    있으면 시연 대본의 문장을 차례로 돌려준다.
    """
    global _next_sentence
    if not mock_enabled():
        raise NotImplementedError("실제 문장 인식은 아직 없다. SIGNLENS_MOCK=1로 실행한다.")
    if frame_count <= 0:
        return {"status": "retry", "words": [], "is_question": False}
    words = _MOCK_SENTENCES[_next_sentence % len(_MOCK_SENTENCES)]
    _next_sentence += 1
    return {
        "status": "ok",
        "words": [{"word": w, "confidence": 0.8} for w in words],
        "is_question": True,
    }
