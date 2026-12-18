"""프레임 한 장에서 손, 몸, 얼굴 좌표를 뽑는다.

MediaPipe Landmarker(mediapipe.tasks.python.vision)를 사전학습 그대로 쓴다.
프레임은 메모리의 RGB 배열로만 다룬다. 파일로 저장하지 않는다.

좌표는 MediaPipe 원본 그대로 가로, 세로를 각각 0~1로 나눈 값(x, y)과 z다.
이미지 너비와 높이를 곱해 비율을 되돌리는 일은 전처리에서 한다.
그래서 결과에 이미지 너비와 높이를 함께 담는다.

검출되지 않은 부위는 좌표를 0으로 두되, 검출 여부(*_detected)를 따로 담는다.
0 좌표만 보고 검출 여부를 판단하지 않는다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HAND_POINTS = 21
POSE_POINTS = 33
FACE_POINTS = 478  # face_landmarker 기본값(눈동자 포함). 얼굴 공통점 선택은 전처리에서 한다.

HAND_MODEL = "hand_landmarker.task"
POSE_MODEL = "pose_landmarker_lite.task"
FACE_MODEL = "face_landmarker.task"


def default_model_dir() -> Path:
    """models/ 폴더(커밋 금지). LANDMARK_MODEL_DIR 환경변수로 바꿀 수 있다."""
    env = os.getenv("LANDMARK_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "models"


@dataclass
class FrameLandmarks:
    """프레임 한 장의 좌표와 검출 여부.

    hand 라벨은 MediaPipe가 돌려준 값이다. MediaPipe는 입력이 거울상(전면 카메라)이라고
    보고 라벨을 붙인다. AI 허브와 같은 쪽인지는 아직 검증하지 않았다(CLAUDE.md 참고).
    """

    width: int
    height: int
    left_hand: np.ndarray = field(default_factory=lambda: np.zeros((HAND_POINTS, 3), np.float32))
    right_hand: np.ndarray = field(default_factory=lambda: np.zeros((HAND_POINTS, 3), np.float32))
    pose: np.ndarray = field(default_factory=lambda: np.zeros((POSE_POINTS, 3), np.float32))
    face: np.ndarray = field(default_factory=lambda: np.zeros((FACE_POINTS, 3), np.float32))
    pose_visibility: np.ndarray = field(default_factory=lambda: np.zeros(POSE_POINTS, np.float32))
    left_hand_detected: bool = False
    right_hand_detected: bool = False
    pose_detected: bool = False
    face_detected: bool = False


def _to_array(points: Any, expected_min: int) -> np.ndarray | None:
    arr = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
    if arr.shape[0] < expected_min:
        return None
    return arr


def _fit(arr: np.ndarray, n: int) -> np.ndarray:
    """점이 n개보다 많으면 앞의 n개만, 적으면 부족한 만큼 0으로 채운다(검출 플래그는 따로 둔다)."""
    out = np.zeros((n, 3), np.float32)
    k = min(n, arr.shape[0])
    out[:k] = arr[:k]
    return out


class LandmarkExtractor:
    """손, 몸, 얼굴 Landmarker를 한 번 만들어 두고 프레임마다 쓴다.

    landmarkers를 넘기면 그것을 쓴다(테스트용). 넘기지 않으면 model_dir의 .task 파일로 만든다.
    """

    def __init__(self, model_dir: str | Path | None = None, landmarkers: dict | None = None):
        if landmarkers is not None:
            self._hand = landmarkers["hand"]
            self._pose = landmarkers["pose"]
            self._face = landmarkers["face"]
            return
        self._hand, self._pose, self._face = self._build(Path(model_dir) if model_dir else default_model_dir())

    @staticmethod
    def _build(model_dir: Path):
        from mediapipe.tasks.python import BaseOptions, vision

        paths = {name: model_dir / name for name in (HAND_MODEL, POSE_MODEL, FACE_MODEL)}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Landmarker 모델 파일이 없다: {', '.join(missing)}")

        def base(name: str) -> BaseOptions:
            # 경로에 한글이 있으면(윈도우) MediaPipe가 파일을 열지 못해서 바이트로 읽어 넘긴다.
            return BaseOptions(model_asset_buffer=paths[name].read_bytes())

        hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=base(HAND_MODEL), num_hands=2)
        )
        pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=base(POSE_MODEL), num_poses=1)
        )
        face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=base(FACE_MODEL), num_faces=1)
        )
        return hand, pose, face

    def extract(self, frame_rgb: np.ndarray) -> FrameLandmarks:
        """RGB uint8 배열(높이, 너비, 3) 한 장에서 좌표를 뽑는다."""
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
            raise ValueError("frame_rgb는 uint8 RGB 배열(높이, 너비, 3)이어야 한다")
        import mediapipe as mp

        height, width = frame_rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = FrameLandmarks(width=width, height=height)
        self._fill_hands(result, self._hand.detect(image))
        self._fill_pose(result, self._pose.detect(image))
        self._fill_face(result, self._face.detect(image))
        return result

    @staticmethod
    def _fill_hands(out: FrameLandmarks, res: Any) -> None:
        best: dict[str, tuple[float, np.ndarray]] = {}
        for points, handed in zip(res.hand_landmarks, res.handedness):
            arr = _to_array(points, HAND_POINTS)
            if arr is None or not handed:
                continue
            label, score = handed[0].category_name, handed[0].score
            if label not in ("Left", "Right"):
                continue
            # 같은 라벨이 둘이면 점수가 높은 쪽을 쓴다.
            if label not in best or score > best[label][0]:
                best[label] = (score, arr)
        if "Left" in best:
            out.left_hand, out.left_hand_detected = _fit(best["Left"][1], HAND_POINTS), True
        if "Right" in best:
            out.right_hand, out.right_hand_detected = _fit(best["Right"][1], HAND_POINTS), True

    @staticmethod
    def _fill_pose(out: FrameLandmarks, res: Any) -> None:
        if res.pose_landmarks:
            points = res.pose_landmarks[0]
            arr = _to_array(points, POSE_POINTS)
            if arr is not None:
                out.pose, out.pose_detected = _fit(arr, POSE_POINTS), True
                vis = np.array([getattr(p, "visibility", None) or 0.0 for p in points], np.float32)
                out.pose_visibility = vis[:POSE_POINTS]

    @staticmethod
    def _fill_face(out: FrameLandmarks, res: Any) -> None:
        if res.face_landmarks:
            arr = _to_array(res.face_landmarks[0], 468)
            if arr is not None:
                out.face, out.face_detected = _fit(arr, FACE_POINTS), True
