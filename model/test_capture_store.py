"""좌표 저장 단위 테스트. 합성 배열만 쓴다(실제 영상, AI 허브 데이터 없음)."""
import io

import numpy as np
import pytest
from PIL import Image

from model.capture_store import MAX_FRAMES, CaptureRecorder, decode_jpeg
from model.landmarks import FACE_POINTS, HAND_POINTS, POSE_POINTS, FrameLandmarks

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".mp4", ".mov", ".avi", ".webm", ".mkv"}


def lm(hand=True, pose=True, face=True):
    f = FrameLandmarks(width=64, height=48)
    if hand:
        f.left_hand[:] = 0.3
        f.left_hand_detected = True
    if pose:
        f.pose[:] = 0.5
        f.pose_visibility[:] = 0.9
        f.pose_detected = True
    if face:
        f.face[:] = 0.6
        f.face_detected = True
    return f


def recorder(**kw):
    args = dict(word="등록", speaker="s01", is_question=True, mirrored=True)
    args.update(kw)
    return CaptureRecorder(**args)


def test_save_format_and_flags(tmp_path):
    r = recorder()
    for i, f in enumerate([lm(), lm(hand=False), lm(pose=False, face=False)]):
        r.add(f, at=i * 0.1)
    path = r.save(tmp_path)
    assert path == tmp_path / "등록" / "s01_01.npz"
    with np.load(path, allow_pickle=False) as z:
        assert z["pose"].shape == (3, POSE_POINTS, 4)
        assert z["left_hand"].shape == (3, HAND_POINTS, 3) and z["right_hand"].shape == (3, HAND_POINTS, 3)
        assert z["face"].shape == (3, FACE_POINTS, 3)
        assert z["pose_ok"].tolist() == [True, True, False]
        assert z["hand_ok"].tolist() == [[True, False], [False, False], [True, False]]
        assert z["face_ok"].tolist() == [True, True, False]
        assert z["pose"][0, 0, 3] == pytest.approx(0.9)
        assert str(z["word"]) == "등록" and str(z["speaker"]) == "s01"
        assert bool(z["is_question"]) and bool(z["mirrored"])
        assert (int(z["img_w"]), int(z["img_h"])) == (64, 48)
        assert float(z["fps"]) == pytest.approx(10.0)
        assert str(z["mp_version"])


def test_round_number_increments_and_never_overwrites(tmp_path):
    paths = []
    for _ in range(3):
        r = recorder()
        r.add(lm())
        paths.append(r.save(tmp_path).name)
    assert paths == ["s01_01.npz", "s01_02.npz", "s01_03.npz"]


def test_only_npz_is_written(tmp_path):
    r = recorder()
    for _ in range(5):
        r.add(lm())
    r.save(tmp_path)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert [p.suffix for p in files] == [".npz"]
    assert not any(p.suffix.lower() in IMAGE_SUFFIXES for p in files)


def test_empty_recording_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        recorder().save(tmp_path)
    assert not list(tmp_path.rglob("*.npz"))


@pytest.mark.parametrize("word", ["", "../x", "a/b", "a b", "가" * 21, "..", "등록\\x"])
def test_bad_word_rejected(word):
    with pytest.raises(ValueError):
        recorder(word=word)


@pytest.mark.parametrize("speaker", ["", "홍길동", "s", "S01", "s01/../x", "s1234"])
def test_bad_speaker_rejected(speaker):
    with pytest.raises(ValueError):
        recorder(speaker=speaker)


def test_frame_limit():
    r = recorder()
    for _ in range(MAX_FRAMES):
        r.add(lm())
    with pytest.raises(ValueError):
        r.add(lm())


def test_summary_counts():
    r = recorder()
    r.add(lm())
    r.add(lm(hand=False, face=False))
    assert r.summary() == {"frames": 2, "hand_frames": 1, "pose_frames": 2, "face_frames": 1}


def test_decode_jpeg_in_memory(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 200, 30)).save(buf, "JPEG")
    arr = decode_jpeg(buf.getvalue())
    assert arr.shape == (24, 32, 3) and arr.dtype == np.uint8
    assert not list(tmp_path.iterdir())


def test_decode_rejects_garbage():
    with pytest.raises(Exception):
        decode_jpeg(b"not a jpeg")
