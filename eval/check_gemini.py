"""실제 Gemini로 문장화를 시험한다. 입력마다 3번 불러 문장이 같은지, 응답 시간이 2초 안인지 본다.

실행: python eval/check_gemini.py   (저장소 루트에서, .env에 GEMINI_API_KEY 필요)
보내는 것은 단어 배열과 is_question뿐이다. 키는 출력하지 않는다.
"""
import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import server.sentence as sen  # noqa: E402

CASES = [
    ["교통카드", "충전", "방법"],
    ["엘리베이터", "어디"],
    ["엘리베이터", "고장"],
    ["교통카드", "어디"],
    ["어디", "방법", "충전"],
]
REPEAT = 3
# 무료 한도(분당 호출 수)에 걸리면 429로 문장 틀이 쓰인다. 호출 사이에 간격을 둔다.
PAUSE_SEC = float(os.getenv("CHECK_PAUSE_SEC", "5"))


async def main() -> int:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY가 없어 시험하지 못했다")
        return 1
    sen.prepare()
    await sen.make_sentence(["엘리베이터", "어디"], False)  # 연결을 데우는 호출. 표에는 넣지 않는다
    print(f"모델 {sen.llm_model()}, 제한 {sen.llm_timeout()}초, 입력마다 {REPEAT}회, is_question=false")
    print("| 입력 | 결과(회차별) | 같은가 | 출처 | 응답 시간(초) | 최대 |")
    print("|---|---|---|---|---|---|")
    slowest = 0.0
    for words in CASES:
        outs, sources, times = [], [], []
        for _ in range(REPEAT):
            t = time.perf_counter()
            r = await sen.make_sentence(words, False)
            times.append(time.perf_counter() - t)
            await asyncio.sleep(PAUSE_SEC)
            outs.append("(다시 표현해 주세요)" if r.get("retry") else r["sentence"])
            sources.append(r["source"])
        same = "같음" if len(set(outs)) == 1 else "다름"
        slowest = max(slowest, max(times))
        print(f"| {'+'.join(words)} | {' / '.join(sorted(set(outs)))} | {same} | {','.join(sorted(set(sources)))} "
              f"| {', '.join(f'{x:.2f}' for x in times)} | {max(times):.2f} |")
    print(f"가장 느린 응답: {slowest:.2f}초 ({'2초 안' if slowest <= sen.llm_timeout() else '2초 초과'})")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
