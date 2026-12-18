"""프레임 → 좌표 변환을 서버의 다른 통신과 분리한다.

- 프레임(JPEG)은 메모리에서만 디코딩해 좌표를 뽑고 바로 버린다. 파일로 저장하지 않는다.
- 변환은 별도 스레드에서 한다. 이벤트 루프(웹소켓, 화면 이벤트)를 막지 않는다.
- 변환이 밀리면 오래된 프레임부터 건너뛴다(SIGNLENS_MAX_PENDING_FRAMES, 기본 4).
- 좌표는 호출한 쪽이 비울 때까지(현재 단어나 문장 동안만) 메모리에 둔다.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Callable

from model.landmarks import FrameLandmarks


def process_frame(jpeg: bytes) -> FrameLandmarks:
    """JPEG 한 장 → 좌표. 테스트에서는 이 함수를 바꿔 끼운다."""
    from model.capture_store import decode_jpeg
    from server.record import get_extractor

    return get_extractor().extract(decode_jpeg(jpeg))


def max_pending() -> int:
    try:
        return max(1, int(os.getenv("SIGNLENS_MAX_PENDING_FRAMES", "4")))
    except ValueError:
        return 4


class FrameExtractor:
    def __init__(self, sink: Callable[[FrameLandmarks, float], None] | None = None, keep: bool = True):
        self._pending: deque[tuple[bytes, float]] = deque()
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._task: asyncio.Task | None = None
        self._sink = sink
        self._keep = keep  # False면 좌표를 쌓지 않고 sink로만 넘긴다
        self.coords: list[tuple[FrameLandmarks, float]] = []  # (좌표, 도착 시각)
        self.dropped = 0

    def submit(self, jpeg: bytes, at: float | None = None) -> None:
        if len(self._pending) >= max_pending():
            self._pending.popleft()  # 밀리면 가장 오래된 프레임을 건너뛴다
            self.dropped += 1
        self._pending.append((jpeg, time.monotonic() if at is None else at))
        self._idle.clear()
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            while self._pending:
                jpeg, at = self._pending.popleft()
                try:
                    lm = await asyncio.to_thread(process_frame, jpeg)
                except Exception:
                    continue  # 깨진 프레임 한 장은 건너뛴다
                finally:
                    del jpeg
                if self._keep:
                    self.coords.append((lm, at))
                if self._sink:
                    self._sink(lm, at)
            self._idle.set()
            self._wake.clear()
            await self._wake.wait()

    async def flush(self, timeout: float = 3.0) -> list[FrameLandmarks]:
        """밀린 프레임까지 처리한 뒤 모은 좌표를 돌려주고 비운다."""
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except asyncio.TimeoutError:
            pass
        coords, self.coords = self.coords, []
        return [lm for lm, _ in coords]

    async def flush_timed(self, timeout: float = 3.0) -> list[tuple[FrameLandmarks, float]]:
        """flush와 같지만 (좌표, 도착 시각) 쌍을 돌려준다. 시각은 시간 재표본화에 쓴다."""
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except asyncio.TimeoutError:
            pass
        coords, self.coords = self.coords, []
        return coords

    def idle(self) -> bool:
        """밀린 프레임이 없고 변환 중인 프레임도 없다."""
        return self._idle.is_set()

    def reset(self) -> None:
        self._pending.clear()
        self.coords = []
        self.dropped = 0

    def close(self) -> None:
        self.reset()
        if self._task:
            self._task.cancel()
