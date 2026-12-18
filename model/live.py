"""실시간 프레임의 좌표(FrameLandmarks 목록)를 인식기가 받는 내부 형식으로 바꾼다.

촬영 도구(record)와 같은 capture_to_internal을 쓴다. 실시간 프레임은 /capture/에서
좌우 반전 없이 보내므로 mirrored=False다(촬영 도구도 "좌우 반전"을 끄고 촬영한다).
"""
from __future__ import annotations

import numpy as np

from model import preprocess as pp
from model.landmarks import FrameLandmarks


def frames_to_internal(frames: list[FrameLandmarks]) -> tuple[np.ndarray, np.ndarray]:
    """(xy, valid). 프레임이 없으면 ValueError."""
    if not frames:
        raise ValueError("프레임이 없다")
    pose = np.stack([np.concatenate([f.pose, f.pose_visibility[:, None]], axis=1) for f in frames])
    xy, valid, _ = pp.capture_to_internal(
        pose,
        np.stack([f.left_hand for f in frames]),
        np.stack([f.right_hand for f in frames]),
        np.array([f.pose_detected for f in frames], bool),
        np.array([[f.left_hand_detected, f.right_hand_detected] for f in frames], bool),
        frames[0].width, frames[0].height, False,
    )
    return xy, valid
