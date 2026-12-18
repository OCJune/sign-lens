"""단어 배열 → 문장. 지금은 문장 틀만 쓴다. LLM은 연결하지 않았다."""

_TEMPLATES = {
    ("장애인", "등록", "방법"): "장애인 등록은 어떻게 하나요?",
    ("서류", "어디"): "서류는 어디에서 받나요?",
}


def make_sentence(words: list[str], is_question: bool) -> dict:
    key = tuple(words)
    if key in _TEMPLATES:
        sentence = _TEMPLATES[key]
    else:
        # 입력에 없는 내용은 덧붙이지 않는다.
        sentence = " ".join(words) + ("?" if is_question else ".")
    return {"sentence": sentence, "source": "template"}
