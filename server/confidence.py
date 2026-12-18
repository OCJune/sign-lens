"""인식 확률이 기준값보다 낮으면 단어를 추측해서 내보내지 않고 다시 입력을 요청한다.

기준값은 SIGNLENS_CONF_THRESHOLD로 바꾼다. 기본값 0.7은 측정으로 정한 값이 아니라
임시 값이다. 인식 모델을 학습한 뒤 평가 결과를 보고 조정한다.
"""
import os

DEFAULT_THRESHOLD = 0.7


def conf_threshold() -> float:
    try:
        value = float(os.getenv("SIGNLENS_CONF_THRESHOLD", DEFAULT_THRESHOLD))
    except ValueError:
        return DEFAULT_THRESHOLD
    return value if 0 < value <= 1 else DEFAULT_THRESHOLD


def _low(confidence) -> bool:
    # 확률이 없거나 숫자가 아니면 낮은 것으로 본다. 기준값과 같으면 통과한다.
    return not isinstance(confidence, (int, float)) or not confidence >= conf_threshold()


def gate_word(result: dict) -> dict:
    """단어 모드의 인식 결과. 낮으면 word를 null로 바꾼 retry를 돌려준다."""
    if result.get("status") != "ok" or not _low(result.get("confidence")):
        return result
    return {"status": "retry", "word": None, "confidence": result.get("confidence") or 0.0, "is_question": False}


def gate_utterance(result: dict) -> dict:
    """대화 모드의 문장 결과. 단어 하나라도 낮으면 문장 전체를 retry로 돌린다."""
    if result.get("status") != "ok":
        return result
    if result["words"] and not any(_low(w.get("confidence")) for w in result["words"]):
        return result
    return {"status": "retry", "words": [], "is_question": False}
