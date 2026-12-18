"""대화 모드 상태 기계. SIGNLENS_INPUT_MODE=conversation일 때 쓴다.

대기(idle) → 수어 중(signing) → 문장 확인 중(confirming) → 음성 출력(speaking)
→ 직원 답변(reply) → 수어 중(signing). 확인 중에 다시를 누르면 수어 중으로 돌아간다.
signing 상태가 아니면 프레임을 인식에 쓰지 않고 버린다.

SIGNLENS_MOCK=1이면 프레임 수만 센다(임시 인식기). SIGNLENS_MOCK=0이면 프레임을 좌표로 바꿔
쓴다. 손이 움직이다가 WORD_PAUSE(기본 0.4초) 이상 쉬면 한 단어가 끝난 것으로 보고 그 구간을
인식한다. SIGNLENS_SENTENCE_PAUSE(기본 1.2초) 이상 쉬면 문장 끝이다. 프레임은 좌표를 뽑은
뒤 바로 버리고, 좌표는 지금 인식 중인 단어 구간 동안만 메모리에 둔다.
"""
import asyncio
import os
import time
from typing import Awaitable, Callable

from model.landmarks import FrameLandmarks
from model.motion import MotionTracker
from model.recognizer import mock_enabled, recognize_utterance
from server.confidence import gate_utterance
from server.sentence import make_sentence

RETRY = {"status": "retry", "words": [], "is_question": False}


def merge_words(words: list[dict]) -> list[dict]:
    """연속으로 같은 단어는 하나로 합친다. 확률은 큰 쪽을 남긴다. 문장화 입력과 화면 표시를 같게 한다."""
    merged: list[dict] = []
    for w in words:
        if merged and merged[-1]["word"] == w["word"]:
            merged[-1]["confidence"] = max(merged[-1]["confidence"], w["confidence"])
        else:
            merged.append(dict(w))
    return merged
MIN_SEGMENT_FRAMES = 5  # 움직인 프레임이 이보다 적은 구간은 단어로 보지 않는다(손떨림, 오검출)
WATCH_INTERVAL = 0.05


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


def word_pause_seconds() -> float:
    """손이 움직이다 이 시간 이상 쉬면 단어 경계. 문장 끝 시간보다 짧아야 한다. 임시 값이다."""
    return min(_seconds("SIGNLENS_WORD_PAUSE", 0.4), pause_seconds() * 0.9)


def segment_mode() -> str:
    """pause: 짧은 멈춤을 단어 경계로 본다(기본). window: 멈춤 없이 이어지는 동작을 겹치는 창으로 훑는다."""
    return "window" if os.getenv("SIGNLENS_SEGMENT", "pause") == "window" else "pause"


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
        # 실제 인식(SIGNLENS_MOCK=0): 현재 단어 구간의 좌표만 둔다
        self._extractor = None
        self._extractor_loop = None
        self._motion = MotionTracker()
        self._seg: list[FrameLandmarks] = []
        self._seg_at: list[float] = []  # window 방식에서 창을 시간으로 자를 때 쓴다
        self._moving = 0  # 현재 구간에서 움직인 프레임 수
        self._last_move = 0.0
        self._in_seg = False
        self._word_tasks: list[asyncio.Task] = []
        self._watch_task: asyncio.Task | None = None

    def _cancel_timers(self) -> None:
        for task in (self._pause_task, self._max_task, self._watch_task):
            if task and task is not asyncio.current_task():
                task.cancel()
        self._pause_task = self._max_task = self._watch_task = None

    def _reset_real(self) -> None:
        """좌표와 구간 상태를 비운다. 문장이 끝나거나 대화가 끝날 때 부른다."""
        if self._extractor:
            self._extractor.reset()
        self._motion.reset()
        self._seg = []
        self._seg_at = []
        self._moving = 0
        self._in_seg = False
        for task in self._word_tasks:
            task.cancel()
        self._word_tasks = []

    def snapshot(self) -> dict:
        return {"type": "state", "state": self.state, "recognizing": self.state == "signing"}

    async def _set_state(self, state: str) -> None:
        self.state = state
        await self.emit(self.snapshot())

    async def _enter_signing(self) -> None:
        """수어 중으로 들어간다. 이전 문장의 프레임 수와 타이머를 남기지 않는다."""
        self._cancel_timers()
        self._reset_real()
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
            self._reset_real()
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

    def frame(self, jpeg: bytes | None = None) -> None:
        """프레임 한 장이 도착했다. 프레임은 보관하지 않는다.

        임시 인식기는 수만 센다. 실제 인식은 별도 스레드에서 좌표로 바꾼다(밀리면 오래된 프레임을 건너뛴다).
        """
        if self.state != "signing" or self._busy:
            return  # 확인, 음성 출력, 답변 중과 문장 처리 중에는 프레임을 쓰지 않는다
        self.frames += 1
        if not mock_enabled() and jpeg is not None:
            loop = asyncio.get_running_loop()
            if self._extractor is None or self._extractor_loop is not loop:
                from server.extract import FrameExtractor

                if self._extractor:
                    self._extractor.close()
                self._extractor = FrameExtractor(sink=self._on_landmarks, keep=False)
                self._extractor_loop = loop
            self._extractor.submit(jpeg)
        if self.frames == 1:
            self._max_task = asyncio.create_task(self._max_timeout())
            if not mock_enabled():
                self._watch_task = asyncio.create_task(self._watch())

    # ----- 실제 인식: 좌표로 멈춤을 판단한다 -----
    def _on_landmarks(self, lm: FrameLandmarks, at: float) -> None:
        if self.state != "signing" or self._busy:
            return
        if self._motion.update(lm, at):
            self._last_move = at
            self._moving += 1
            self._in_seg = True
        if self._in_seg:
            self._seg.append(lm)
            self._seg_at.append(at)

    def _close_segment(self) -> None:
        """쉬는 시간이 단어 경계를 넘었다. 지금까지의 구간을 인식하러 보낸다."""
        seg, at, moving = self._seg, self._seg_at, self._moving
        self._seg, self._seg_at, self._moving, self._in_seg = [], [], 0, False
        self._motion.reset()
        if moving >= MIN_SEGMENT_FRAMES:
            self._word_tasks.append(asyncio.create_task(self._recognize_segment(seg, at)))

    @staticmethod
    async def _recognize_segment(seg: list[FrameLandmarks], at: list[float]) -> dict:
        from model.word_recognizer import recognize_word

        try:
            return await asyncio.to_thread(recognize_word, seg, at)
        except Exception as e:  # 기준 동작이 없는 경우 포함. 추측하지 않고 retry로 처리한다
            print(f"단어 인식 실패: {e}")
            return {"status": "retry", "word": None, "confidence": 0.0, "is_question": False}

    @staticmethod
    async def _recognize_windows(seg: list[FrameLandmarks], at: list[float]) -> dict:
        from model.windows import recognize_windows
        from model.word_recognizer import get_recognizer

        try:
            return await asyncio.to_thread(lambda: recognize_windows(get_recognizer(), seg, at))
        except Exception as e:  # 기준 동작이 없는 경우 포함. 추측하지 않고 retry로 처리한다
            print(f"문장 인식 실패: {e}")
            return dict(RETRY)

    async def _watch(self) -> None:
        """쉬는 시간을 재서 단어 경계와 문장 끝을 정한다."""
        while self.state == "signing" and not self._busy:
            await asyncio.sleep(WATCH_INTERVAL)
            if self._extractor and not self._extractor.idle():
                continue  # 밀린 프레임이 남았으면 아직 판단하지 않는다
            if not (self._in_seg or self._word_tasks):
                continue  # 아직 아무 동작도 없었다
            rest = time.monotonic() - self._last_move
            if self._in_seg and rest >= word_pause_seconds() and segment_mode() == "pause":
                self._close_segment()
            if rest >= pause_seconds() and (segment_mode() == "window" or not self._in_seg):
                await self._finish()
                return

    async def _collect_words(self) -> dict:
        """닫힌 구간들의 인식 결과를 순서대로 모아 문장 결과로 만든다."""
        if segment_mode() == "window":
            seg, at = self._seg, self._seg_at
            self._seg, self._seg_at, self._in_seg = [], [], False
            return await self._recognize_windows(seg, at)
        if self._in_seg:
            self._close_segment()
        results = [await t for t in self._word_tasks]
        self._word_tasks = []
        if not results or any(r["status"] != "ok" for r in results):
            return dict(RETRY)  # 한 단어라도 모호하면 추측하지 않는다
        return {"status": "ok", "is_question": bool(results[-1].get("is_question")),
                "words": merge_words([{"word": r["word"], "confidence": r["confidence"]} for r in results])}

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
                self._reset_real()
            elif not mock_enabled():
                result = gate_utterance(await self._collect_words())
                self._reset_real()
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
            if sentence.get("retry"):
                # LLM이 뜻을 정할 수 없다고 했다. 단어를 이어 붙이지 않고 기존 retry로 다시 입력을 받는다
                await self.emit({"type": "utterance", "id": uid, **RETRY})
                return
            await self.emit({"type": "sentence", "id": uid, **sentence})
            await self._set_state("confirming")
        finally:
            if epoch == self._epoch:
                self._busy = False
