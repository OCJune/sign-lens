"""대화 모드 상태 기계. SIGNLENS_INPUT_MODE=conversation일 때 쓴다.

대기(idle) → 수어 중(signing) → 문장 확인 중(confirming) → 음성 출력(speaking)
→ 직원 답변(reply) → 수어 중(signing). 확인 중에 다시를 누르면 수어 중으로 돌아간다.
signing 상태가 아니면 프레임을 인식에 쓰지 않고 버린다. 프레임과 좌표는 쌓지 않고
프레임 수만 센다.
"""
import asyncio
import os
from typing import Awaitable, Callable

from model.recognizer import mock_enabled, recognize_utterance
from server.confidence import gate_utterance
from server.sentence import make_sentence

RETRY = {"status": "retry", "words": [], "is_question": False}


def input_mode() -> str:
    return "conversation" if os.getenv("SIGNLENS_INPUT_MODE", "word") == "conversation" else "word"


def _seconds(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


def pause_seconds() -> float:
    """손이 내려가거나 멈춘 채 이 시간이 지나면 문장이 끝난 것으로 본다."""
    return _seconds("SIGNLENS_SENTENCE_PAUSE", 1.2)


def max_sentence_seconds() -> float:
    """한 문장이 이 시간을 넘으면 끊고 retry를 보낸다."""
    return _seconds("SIGNLENS_MAX_SENTENCE", 15.0)


class Conversation:
    def __init__(self, emit: Callable[[dict], Awaitable[None]]):
        self.emit = emit
        self.state = "idle"
        self.frames = 0
        self.utterance_id = 0
        self._pause_task: asyncio.Task | None = None
        self._max_task: asyncio.Task | None = None

    def _cancel_timers(self) -> None:
        for task in (self._pause_task, self._max_task):
            if task and task is not asyncio.current_task():
                task.cancel()
        self._pause_task = self._max_task = None

    def snapshot(self) -> dict:
        return {"type": "state", "state": self.state, "recognizing": self.state == "signing"}

    async def _set_state(self, state: str) -> None:
        self.state = state
        await self.emit(self.snapshot())

    async def signal(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "conversation_start" and self.state == "idle":
            self.frames = 0
            self.utterance_id = 0
            await self._set_state("signing")
        elif kind == "conversation_end" and self.state != "idle":
            self._cancel_timers()
            self.frames = 0
            await self._set_state("idle")
        elif kind == "sentence_end" and self.state == "signing":
            await self._finish(retry=mock_enabled() and bool(data.get("mock_retry")))
        elif kind == "mock_hands_down" and mock_enabled():
            self.hands_down()
        elif kind == "confirm" and self.state == "confirming":
            await self._set_state("speaking")
        elif kind == "speak_done" and self.state == "speaking":
            await self._set_state("reply")
        elif kind == "again" and self.state == "confirming":
            await self._set_state("signing")
        elif kind == "reply_done" and self.state == "reply":
            await self._set_state("signing")

    def frame(self) -> None:
        """프레임 한 장이 도착했다. 내용은 보관하지 않고 수만 센다."""
        if self.state != "signing":
            return  # 확인, 음성 출력, 답변 중에는 수어 인식을 멈춘다
        self.frames += 1
        if self.frames == 1:
            self._max_task = asyncio.create_task(self._max_timeout())

    def hands_down(self) -> None:
        """손이 내려갔거나 거의 멈췄다. 실제 인식기가 생기면 좌표로 판단해 이 함수를 부른다."""
        if self.state != "signing":
            return
        if self._pause_task:
            self._pause_task.cancel()
        self._pause_task = asyncio.create_task(self._pause_then_finish())

    async def _pause_then_finish(self) -> None:
        await asyncio.sleep(pause_seconds())
        if self.frames > 0:  # 아무 동작도 없었으면 문장으로 보지 않는다
            await self._finish()

    async def _max_timeout(self) -> None:
        await asyncio.sleep(max_sentence_seconds())
        if self.state == "signing":
            await self._finish(retry=True)

    async def _finish(self, retry: bool = False) -> None:
        count, self.frames = self.frames, 0
        self._cancel_timers()
        if retry:
            result = dict(RETRY)
        else:
            try:
                result = gate_utterance(recognize_utterance(count))
            except NotImplementedError:
                result = dict(RETRY)
        self.utterance_id += 1
        await self.emit({"type": "utterance", "id": self.utterance_id, **result})
        if result["status"] != "ok":
            return  # 수어 중으로 남아 다시 입력을 받는다
        words = [w["word"] for w in result["words"]]
        # 문장화는 문장마다 한 번만 부른다
        sentence = make_sentence(words, result["is_question"])
        await self.emit({"type": "sentence", "id": self.utterance_id, **sentence})
        await self._set_state("confirming")
