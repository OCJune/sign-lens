"""좌표 추출 단위 테스트. 합성 배열만 쓴다(실제 영상, AI 허브 데이터 없음)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from model.landmarks import (
    FACE_POINTS,
    FACE_MODEL,
    HAND_MODEL,
    HAND_POINTS,
    POSE_MODEL,
    POSE_POINTS,
    LandmarkExtractor,
    default_model_dir,
)


def pts(n, base=0.5):
    return [NS(x=base, y=base + 0.1, z=0.01) for _ in range(n)]


def hand(label, score, base):
    return pts(HAND_POINTS, base), [NS(category_name=label, score=score)]


class FakeHand:
    def __init__(self, hands=()):
        self.hands = hands

    def detect(self, image):
        return NS(hand_landmarks=[h[0] for h in self.hands], handedness=[h[1] for h in self.hands])


class FakePose:
    def __init__(self, n=None):
        self.n = n

    def detect(self, image):
        return NS(pose_landmarks=[pts(self.n)] if self.n else [])


class FakeFace:
    def __init__(self, n=None):
        self.n = n

    def detect(self, image):
        return NS(face_landmarks=[pts(self.n)] if self.n else [])


def extractor(hands=(), pose=None, face=None):
    return LandmarkExtractor(landmarkers={"hand": FakeHand(hands), "pose": FakePose(pose), "face": FakeFace(face)})


FRAME = np.zeros((48, 64, 3), np.uint8)


def test_all_detected():
    r = extractor([hand("Left", 0.9, 0.2), hand("Right", 0.8, 0.7)], POSE_POINTS, FACE_POINTS).extract(FRAME)
    assert (r.left_hand_detected, r.right_hand_detected, r.pose_detected, r.face_detected) == (True,) * 4
    assert r.left_hand.shape == (HAND_POINTS, 3) and r.pose.shape == (POSE_POINTS, 3)
    assert r.face.shape == (FACE_POINTS, 3)
    assert r.left_hand[0, 0] == pytest.approx(0.2) and r.right_hand[0, 0] == pytest.approx(0.7)
    assert (r.width, r.height) == (64, 48)


def test_nothing_detected_is_flagged_not_just_zero():
    r = extractor().extract(FRAME)
    assert not (r.left_hand_detected or r.right_hand_detected or r.pose_detected or r.face_detected)
    assert not r.left_hand.any() and not r.pose.any() and not r.face.any()


def test_one_hand_only():
    r = extractor([hand("Right", 0.9, 0.6)], POSE_POINTS, FACE_POINTS).extract(FRAME)
    assert r.right_hand_detected and not r.left_hand_detected
    assert not r.left_hand.any()


def test_same_label_twice_keeps_higher_score():
    r = extractor([hand("Left", 0.6, 0.1), hand("Left", 0.95, 0.4)]).extract(FRAME)
    assert r.left_hand_detected and not r.right_hand_detected
    assert r.left_hand[0, 0] == pytest.approx(0.4)


def test_short_landmark_list_is_not_detected():
    r = extractor([hand("Left", 0.9, 0.2)], pose=10, face=100).extract(FRAME)
    assert r.left_hand_detected
    assert not r.pose_detected and not r.face_detected


def test_face_468_points_is_padded_and_detected():
    r = extractor(face=468).extract(FRAME)
    assert r.face_detected and r.face.shape == (FACE_POINTS, 3)


@pytest.mark.parametrize(
    "bad", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32), np.zeros((4, 4, 4), np.uint8)]
)
def test_bad_frame_rejected(bad):
    with pytest.raises(ValueError):
        extractor().extract(bad)


def test_missing_model_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        LandmarkExtractor(model_dir=tmp_path)


_models = default_model_dir()
_have_models = all((_models / n).exists() for n in (HAND_MODEL, POSE_MODEL, FACE_MODEL))


@pytest.mark.skipif(not _have_models, reason="models/ 에 .task 파일이 없다")
def test_real_landmarkers_on_blank_frame_detect_nothing():
    r = LandmarkExtractor().extract(np.zeros((240, 320, 3), np.uint8))
    assert not (r.left_hand_detected or r.right_hand_detected or r.pose_detected or r.face_detected)


def test_pose_visibility_is_kept():
    pose = [NS(x=0.5, y=0.5, z=0.0, visibility=0.25) for _ in range(POSE_POINTS)]

    class P:
        def detect(self, image):
            return NS(pose_landmarks=[pose])

    ex = LandmarkExtractor(landmarkers={"hand": FakeHand(), "pose": P(), "face": FakeFace()})
    r = ex.extract(FRAME)
    assert r.pose_visibility.shape == (POSE_POINTS,)
    assert r.pose_visibility[0] == pytest.approx(0.25)
    assert not extractor().extract(FRAME).pose_visibility.any()
