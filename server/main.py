import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from model.recognizer import mock_enabled, recognize  # noqa: E402
from server.sentence import make_sentence  # noqa: E402

app = FastAPI()
tablets: set[WebSocket] = set()


async def broadcast(message: dict) -> None:
    for ws in list(tablets):
        try:
            await ws.send_json(message)
        except Exception:
            tablets.discard(ws)


class SentenceRequest(BaseModel):
    words: list[str]
    is_question: bool


@app.get("/api/config")
def config() -> dict:
    return {"mock": mock_enabled()}


@app.post("/api/sentence")
async def sentence(req: SentenceRequest) -> dict:
    result = make_sentence(req.words, req.is_question)
    await broadcast({"type": "sentence", **result})
    return result


@app.websocket("/ws/events")
async def events(ws: WebSocket) -> None:
    """태블릿이 단어와 문장 이벤트를 받는 통로."""
    await ws.accept()
    tablets.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        tablets.discard(ws)


@app.websocket("/ws/capture")
async def capture(ws: WebSocket) -> None:
    """스마트폰이 프레임(바이너리)과 구간 신호(텍스트)를 보내는 통로.

    프레임은 개수만 세고 바로 버린다. 저장하지 않는다.
    """
    await ws.accept()
    frames = 0
    in_word = False  # word_start와 word_end 사이에만 true
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            return
        if message.get("bytes") is not None:
            if in_word:
                frames += 1
            continue
        try:
            data = json.loads(message.get("text") or "")
        except json.JSONDecodeError:
            continue
        kind = data.get("type") if isinstance(data, dict) else None
        if kind == "word_start":
            frames = 0
            in_word = True
        elif kind == "word_end":
            was_in_word, in_word = in_word, False
            if was_in_word and frames > 0:
                result = recognize(frames, force_retry=bool(data.get("mock_retry")))
            else:
                # 구간이 없거나 프레임이 없으면 추측하지 않고 다시 입력을 요청한다
                result = {"status": "retry", "word": None, "confidence": 0.0, "is_question": False}
            frames = 0
            await ws.send_json(result)
            await broadcast({"type": "word", **result})


app.mount("/capture", StaticFiles(directory=ROOT / "capture", html=True), name="capture")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
