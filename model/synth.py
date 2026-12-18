"""테스트용 합성 좌표. 실제 사람이나 영상, AI 허브 데이터가 아니다.

단어마다 손의 궤적이 다르고, 화자마다 위치와 속도가 조금씩 다르다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from model.landmarks import FrameLandmarks

W, H = 640, 480
WORD_PARAMS = {  # 단어 번호 -> (가로 진동 횟수, 세로 진동 횟수, 위상)
    0: (1.0, 2.0, 0.0), 1: (2.0, 1.0, 1.2), 2: (3.0, 1.5, 2.4), 3: (1.5, 3.0, 3.6), 4: (2.5, 2.5, 4.8),
}
NAMES = ["교통카드", "충전", "방법", "엘리베이터", "어디"]


def hand_points(cx: float, cy: float) -> np.ndarray:
    pts = np.zeros((21, 3), np.float32)
    for i in range(21):
        pts[i] = [cx + 0.004 * (i % 5), cy + 0.004 * (i // 5), 0.0]
    pts[0] = [cx, cy, 0.0]  # 손목
    return pts


def sign_frames(word: int, speaker: int = 0, rng: np.random.Generator | None = None, frames: int = 30,
                lead: int = 6, tail: int = 6) -> list[FrameLandmarks]:
    """앞뒤로 손이 없는 구간(lead, tail)이 붙은 한 단어의 프레임 목록. 단어 번호가 -1이면 가만히 있는 손."""
    rng = rng or np.random.default_rng(speaker * 100 + max(word, 0))
    fx, fy, ph = WORD_PARAMS.get(word, (0, 0, 0))
    shift = (rng.random(2) - 0.5) * 0.04
    out = []
    n = lead + frames + tail
    for t in range(n):
        f = FrameLandmarks(width=W, height=H)
        f.pose = np.full((33, 3), 0.5, np.float32)
        f.pose[0] = [0.5, 0.3, 0]
        f.pose[11] = [0.6, 0.45, 0]   # 사람의 왼쪽 어깨 = 화면 오른쪽
        f.pose[12] = [0.4, 0.45, 0]
        f.pose_visibility = np.ones(33, np.float32)
        f.pose_detected = True
        if lead <= t < lead + frames:
            u = (t - lead) / frames
            cx = 0.4 + 0.12 * np.sin(2 * np.pi * fx * u + ph) + shift[0] + rng.normal(0, 0.003)
            cy = 0.5 - 0.08 * np.cos(2 * np.pi * fy * u + ph) + shift[1] + rng.normal(0, 0.003)
            if word < 0:
                cx, cy = 0.4 + shift[0], 0.5 + shift[1]
            f.pose[16] = [cx, cy, 0]   # 사람의 오른쪽 손목
            f.right_hand = hand_points(cx, cy)
            f.right_hand_detected = True
        out.append(f)
    return out


def write_capture(path: Path, word_name: str, frames: list[FrameLandmarks], speaker: str) -> None:
    """촬영 도구와 같은 형식의 npz로 쓴다(테스트 폴더에만)."""
    from model.capture_store import CaptureRecorder

    rec = CaptureRecorder(word_name, speaker)
    for i, f in enumerate(frames):
        rec.add(f, at=i / 15)
    arrays = rec.arrays()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
