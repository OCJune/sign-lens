"""좌표로 손이 움직이는지 판단한다. 손이 내려갔거나 거의 멈췄으면 "쉬는 중"이다.

- 손이 보이지 않거나 가슴 아래(어깨 중앙에서 어깨너비만큼 아래)로 내려가면 쉬는 중.
- 손이 보여도 어깨너비 대비 속도가 SIGNLENS_REST_SPEED(초당 어깨너비, 기본 0.3) 아래면 쉬는 중.
- 기본값은 측정으로 정한 값이 아닌 임시 값이다. 실제 촬영으로 조정한다.
짧은 멈춤(단어 경계)과 긴 멈춤(문장 끝)은 쉬는 시간을 재는 쪽(server/conversation.py)이 나눈다.
"""
from __future__ import annotations

import os

import numpy as np

from model.landmarks import FrameLandmarks

MIN_VISIBILITY = 0.3
DEFAULT_SCALE = 0.25  # 어깨를 못 찾았을 때 쓰는 어깨너비(이미지 너비 비율)


def rest_speed() -> float:
    try:
        value = float(os.getenv("SIGNLENS_REST_SPEED", "0.3"))
    except ValueError:
        return 0.3
    return value if value > 0 else 0.3


class MotionTracker:
    def __init__(self) -> None:
        self._prev: tuple[np.ndarray, float] | None = None
        self._speed = 0.0

    def reset(self) -> None:
        self._prev = None
        self._speed = 0.0

    @staticmethod
    def _measure(lm: FrameLandmarks) -> tuple[np.ndarray, bool] | None:
        """(손 위치(어깨너비 단위), 내려갔는지). 손이 없으면 None."""
        wrists = []
        if lm.left_hand_detected:
            wrists.append(lm.left_hand[0, :2])
        if lm.right_hand_detected:
            wrists.append(lm.right_hand[0, :2])
        if not wrists:
            return None
        wh = np.array([lm.width, lm.height], np.float32)
        pos = np.mean(wrists, axis=0) * wh
        scale, down = DEFAULT_SCALE * lm.width, False
        vis = lm.pose_visibility
        if lm.pose_detected and vis[11] >= MIN_VISIBILITY and vis[12] >= MIN_VISIBILITY:
            ls, rs = lm.pose[11, :2] * wh, lm.pose[12, :2] * wh
            width = float(np.linalg.norm(ls - rs))
            if width > 5:
                scale = width
                down = pos[1] > (ls[1] + rs[1]) / 2 + scale
        return pos / scale, down

    def update(self, lm: FrameLandmarks, at: float) -> bool:
        """프레임 한 장을 보고 움직이는 중이면 True."""
        m = self._measure(lm)
        if m is None or m[1]:
            self._prev, self._speed = None, 0.0
            return False
        pos = m[0]
        if self._prev is None:
            self._prev = (pos, at)
            return True  # 손이 올라왔다
        prev, t0 = self._prev
        speed = float(np.linalg.norm(pos - prev)) / max(at - t0, 1e-3)
        self._speed = 0.5 * self._speed + 0.5 * speed
        self._prev = (pos, at)
        return self._speed >= rest_speed()
