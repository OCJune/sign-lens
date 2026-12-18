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
        # 문장을 처리하는 동안(LLM 대기 포함) true. 상태 이름은 늘리지 않고 내부 플래그로 처리한다.
        self._busy = False
        # 대화가 끝나면 올린다. 끝나기 전에 시작한 처리의 늦은 결과를 알아보는 데 쓴다.
        self._epoch = 0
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

    async def _enter_signing(self) -> None:
        """수어 중으로 들어간다. 이전 문장의 프레임 수와 타이머를 남기지 않는다."""
        self._cancel_timers()
        self.frames = 0
        await self._set_state("signing")

    async def signal(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "conversation_start" and self.state == "idle":
            self.utterance_id = 0
            await self._enter_signing()
        elif kind == "conversation_end" and self.state != "idle":
            self._epoch += 1  # 처리 중인 문장이 있으면 그 결과는 버린다
            self._busy = False
            self._cancel_timers()
            self.frames = 0
            await self._set_state("idle")
        elif kind == "sentence_end" and self.state == "signing" and not self._busy:
            await self._finish(retry=mock_enabled() and bool(data.get("mock_retry")))
        elif kind == "mock_hands_down" and mock_enabled():
            self.hands_down()
        elif kind == "confirm" and self.state == "confirming":
            await self._set_state("speaking")
        elif kind == "speak_done" and self.state == "speaking":
            await self._set_state("reply")
        elif kind == "again" and self.state == "confirming":
            await self._enter_signing()
        elif kind == "reply_done" and self.state == "reply":
            await self._enter_signing()

    def frame(self) -> None:
        """프레임 한 장이 도착했다. 내용은 보관하지 않고 수만 센다."""
        if self.state != "signing" or self._busy:
            return  # 확인, 음성 출력, 답변 중과 문장 처리 중에는 프레임을 세지 않는다
        self.frames += 1
        if self.frames == 1:
            self._max_task = asyncio.create_task(self._max_timeout())

    def hands_down(self) -> None:
        """손이 내려갔거나 거의 멈췄다. 실제 인식기가 생기면 좌표로 판단해 이 함수를 부른다."""
        if self.state != "signing" or self._busy:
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
        if self._busy:
            return  # 앞 문장을 처리하는 중이면 다시 시작하지 않는다
        self._busy = True
        epoch = self._epoch
        try:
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
            uid = self.utterance_id  # 이 문장의 id. 기다리는 동안 바뀌어도 이 값을 쓴다
            await self.emit({"type": "utterance", "id": uid, **result})
            if result["status"] != "ok" or epoch != self._epoch:
                return  # 수어 중으로 남아 다시 입력을 받는다
            words = [w["word"] for w in result["words"]]
            # 문장화는 문장마다 한 번만 부른다
            sentence = await make_sentence(words, result["is_question"])
            if epoch != self._epoch:
                return  # 기다리는 동안 대화가 끝났다. 늦게 온 문장은 버린다
            await self.emit({"type": "sentence", "id": uid, **sentence})
            await self._set_state("confirming")
        finally:
            if epoch == self._epoch:
                self._busy = False
