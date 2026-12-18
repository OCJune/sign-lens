import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from model.recognizer import mock_enabled, recognize  # noqa: E402
from server.confidence import gate_word  # noqa: E402
from server.conversation import Conversation, input_mode  # noqa: E402
from server.record import record_session  # noqa: E402
from server.sentence import make_sentence, prepare as prepare_llm  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(prepare_llm)  # 이벤트 루프를 막지 않고 LLM 클라이언트를 준비한다
    yield


app = FastAPI(lifespan=lifespan)
tablets: set[WebSocket] = set()
phones: set[WebSocket] = set()


async def broadcast(message: dict) -> None:
    for ws in list(tablets):
        try:
            await ws.send_json(message)
        except Exception:
            tablets.discard(ws)


async def broadcast_all(message: dict) -> None:
    """대화 모드의 상태와 결과는 태블릿과 스마트폰 모두에 보낸다."""
    await broadcast(message)
    for ws in list(phones):
        try:
            await ws.send_json(message)
        except Exception:
            phones.discard(ws)


conv = Conversation(broadcast_all)


class SentenceRequest(BaseModel):
    words: list[str]
    is_question: bool


@app.get("/api/config")
def config() -> dict:
    return {"mock": mock_enabled(), "mode": input_mode()}


@app.post("/api/sentence")
async def sentence(req: SentenceRequest) -> dict:
    if not req.words:
        # 단어가 없으면 LLM이 내용을 지어낼 수 있으므로 문장화하지 않는다
        raise HTTPException(status_code=400, detail="words가 비어 있습니다")
    result = await make_sentence(req.words, req.is_question)
    await broadcast({"type": "sentence", **result})
    return result


@app.websocket("/ws/events")
async def events(ws: WebSocket) -> None:
    """태블릿이 단어와 문장 이벤트를 받는 통로."""
    await ws.accept()
    tablets.add(ws)
    conversation = input_mode() == "conversation"
    try:
        if conversation:
            await ws.send_json(conv.snapshot())
        while True:
            text = await ws.receive_text()
            if not conversation:
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                await conv.signal(data)
    except WebSocketDisconnect:
        tablets.discard(ws)


async def capture_conversation(ws: WebSocket) -> None:
    """대화 모드: 프레임은 수만 세고 버린다. 상태에 따라 인식을 멈춘다."""
    phones.add(ws)
    try:
        await ws.send_json(conv.snapshot())
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                conv.frame()
                continue
            try:
                data = json.loads(message.get("text") or "")
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                await conv.signal(data)
    finally:
        phones.discard(ws)


@app.websocket("/ws/capture")
async def capture(ws: WebSocket) -> None:
    """스마트폰이 프레임(바이너리)과 구간 신호(텍스트)를 보내는 통로.

    프레임은 개수만 세고 바로 버린다. 저장하지 않는다.
    """
    await ws.accept()
    if input_mode() == "conversation":
        await capture_conversation(ws)
        return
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
                result = gate_word(recognize(frames, force_retry=bool(data.get("mock_retry"))))
            else:
                # 구간이 없거나 프레임이 없으면 추측하지 않고 다시 입력을 요청한다
                result = {"status": "retry", "word": None, "confidence": 0.0, "is_question": False}
            frames = 0
            await ws.send_json(result)
            await broadcast({"type": "word", **result})


@app.websocket("/ws/record")
async def record(ws: WebSocket) -> None:
    """좌표 전용 촬영 도구. 프레임은 좌표로 바꾼 뒤 버리고 npz만 저장한다."""
    await ws.accept()
    await record_session(ws)


app.mount("/capture", StaticFiles(directory=ROOT / "capture", html=True), name="capture")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
