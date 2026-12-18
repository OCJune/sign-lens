"""촬영한 좌표를 npz 파일로 저장한다. 영상과 프레임 이미지는 저장하지 않는다.

파일 위치와 형식은 CLAUDE.md의 "좌표 저장 파일"을 따른다.
    data/capture/{단어}/{화자코드}_{회차}.npz
저장 위치는 SIGNLENS_CAPTURE_DIR 환경변수로 바꿀 수 있다(기본 data/capture, 커밋 금지).
"""
from __future__ import annotations

import io
import os
import re
import time
from pathlib import Path

import numpy as np

from model.landmarks import FACE_POINTS, HAND_POINTS, POSE_POINTS, FrameLandmarks

MAX_FRAMES = 600  # 15fps 기준 약 40초. 메모리가 커지지 않게 막는다.
MAX_JPEG_BYTES = 4_000_000
MAX_SIDE = 4096

_WORD_RE = re.compile(r"^[가-힣A-Za-z0-9]{1,20}$")
_SPEAKER_RE = re.compile(r"^s\d{2,3}$")  # 이름 대신 s01 같은 코드


def default_capture_dir() -> Path:
    env = os.getenv("SIGNLENS_CAPTURE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "data" / "capture"


def validate_word(word: str) -> str:
    if not isinstance(word, str) or not _WORD_RE.match(word):
        raise ValueError("단어는 한글, 영문, 숫자만 20자까지 쓸 수 있어요")
    return word


def validate_speaker(speaker: str) -> str:
    if not isinstance(speaker, str) or not _SPEAKER_RE.match(speaker):
        raise ValueError("화자 코드는 s01처럼 s와 숫자로 적어 주세요(이름은 쓰지 않아요)")
    return speaker


def decode_jpeg(data: bytes) -> np.ndarray:
    """JPEG 바이트를 메모리에서만 RGB 배열로 바꾼다. 파일로 쓰지 않는다."""
    if len(data) > MAX_JPEG_BYTES:
        raise ValueError("프레임이 너무 커요")
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        if max(img.size) > MAX_SIDE:
            raise ValueError("프레임 크기가 너무 커요")
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


class CaptureRecorder:
    """한 번의 촬영 동안 프레임별 좌표를 모은다. 프레임 이미지는 받지 않는다."""

    def __init__(self, word: str, speaker: str, is_question: bool = False, mirrored: bool = False):
        self.word = validate_word(word)
        self.speaker = validate_speaker(speaker)
        self.is_question = bool(is_question)
        self.mirrored = bool(mirrored)
        self._frames: list[FrameLandmarks] = []
        self._times: list[float] = []

    def __len__(self) -> int:
        return len(self._frames)

    def add(self, lm: FrameLandmarks, at: float | None = None) -> None:
        if len(self._frames) >= MAX_FRAMES:
            raise ValueError("촬영이 너무 길어요. 다시 촬영해 주세요")
        self._frames.append(lm)
        self._times.append(time.monotonic() if at is None else at)

    def fps(self) -> float:
        if len(self._times) < 2 or self._times[-1] <= self._times[0]:
            return 0.0
        return round((len(self._times) - 1) / (self._times[-1] - self._times[0]), 2)

    def summary(self) -> dict:
        n = len(self._frames)
        return {
            "frames": n,
            "hand_frames": sum(f.left_hand_detected or f.right_hand_detected for f in self._frames),
            "pose_frames": sum(f.pose_detected for f in self._frames),
            "face_frames": sum(f.face_detected for f in self._frames),
        }

    def arrays(self) -> dict:
        fr = self._frames
        if not fr:
            raise ValueError("저장할 프레임이 없어요")
        import mediapipe

        pose = np.stack([np.concatenate([f.pose, f.pose_visibility[:, None]], axis=1) for f in fr])
        return {
            "pose": pose.astype(np.float32),
            "left_hand": np.stack([f.left_hand for f in fr]),
            "right_hand": np.stack([f.right_hand for f in fr]),
            "face": np.stack([f.face for f in fr]),
            "pose_ok": np.array([f.pose_detected for f in fr], dtype=bool),
            "hand_ok": np.array([[f.left_hand_detected, f.right_hand_detected] for f in fr], dtype=bool),
            "face_ok": np.array([f.face_detected for f in fr], dtype=bool),
            "word": np.array(self.word),
            "is_question": np.array(self.is_question),
            "speaker": np.array(self.speaker),
            "fps": np.array(self.fps(), dtype=np.float32),
            "img_w": np.array(fr[0].width),
            "img_h": np.array(fr[0].height),
            "mirrored": np.array(self.mirrored),
            "mp_version": np.array(mediapipe.__version__),
        }

    def save(self, root: str | Path | None = None) -> Path:
        """data/capture/{단어}/{화자코드}_{회차}.npz로 저장한다. 같은 이름은 덮어쓰지 않고 회차를 올린다."""
        arrays = self.arrays()
        folder = Path(root) if root else default_capture_dir()
        folder = folder / self.word
        folder.mkdir(parents=True, exist_ok=True)
        for n in range(1, 1000):
            path = folder / f"{self.speaker}_{n:02d}.npz"
            try:
                with open(path, "xb") as f:  # 이미 있으면 실패해서 덮어쓰지 않는다
                    np.savez_compressed(f, **arrays)
                return path
            except FileExistsError:
                continue
        raise RuntimeError("회차가 너무 많아요")


__all__ = ["CaptureRecorder", "decode_jpeg", "default_capture_dir", "validate_speaker", "validate_word",
           "HAND_POINTS", "POSE_POINTS", "FACE_POINTS"]
