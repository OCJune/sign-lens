"""aihub_reader 테스트. 임시 폴더에 가짜 JSON과 zip만 만든다(실제 AI 허브 데이터 없음)."""
import json
import zipfile

import numpy as np
import pytest

from model import aihub_reader as ar
from model.preprocess_v2 import K


def frame(video, i):
    return f"{video}_{i:012d}_keypoints.json"


def fake_json(i):
    return {"version": 1.3, "people": [{"pose_keypoints_2d": [0.0] * 75}]}


@pytest.fixture
def root(tmp_path):
    base = tmp_path / "39600_F"
    (base / "a").mkdir(parents=True)
    # 폴더 안 JSON (깊이 2단계)
    for i in range(3):
        (base / "a" / frame("NIA_SL_WORD0001_REAL01_F", i)).write_text(json.dumps(fake_json(i)), encoding="utf-8")
    # 각도 표시가 있으면 L은 걸러진다
    for i in range(2):
        (base / "a" / frame("NIA_SL_WORD0002_REAL01_L", i)).write_text(json.dumps(fake_json(i)), encoding="utf-8")
    # zip 안 JSON
    zpath = base / "b.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for i in range(2):
            z.writestr(f"x/y/{frame('NIA_SL_WORD0003_REAL02_F', i)}", json.dumps(fake_json(i)))
    return tmp_path


def test_index_finds_folder_and_zip_recursively(root):
    idx = ar.index_coords(root)
    assert set(idx) == {"NIA_SL_WORD0001_REAL01_F", "NIA_SL_WORD0002_REAL01_L", "NIA_SL_WORD0003_REAL02_F"}
    assert len(idx["NIA_SL_WORD0001_REAL01_F"]) == 3
    assert idx["NIA_SL_WORD0003_REAL02_F"][0][0] == "zip"


def test_front_filter_keeps_only_F_when_angles_exist(root):
    idx = ar.front_only(ar.index_coords(root))
    assert set(idx) == {"NIA_SL_WORD0001_REAL01_F", "NIA_SL_WORD0003_REAL02_F"}


def test_front_filter_keeps_all_without_angle_tags():
    idx = {"NIA_SL_WORD0001_REAL01": [], "NIA_SL_WORD0002_REAL02": []}
    assert ar.front_only(idx) == idx


def test_load_frames_reads_folder_and_zip_in_order(root):
    idx = ar.front_only(ar.index_coords(root))
    frames = ar.load_frames(idx["NIA_SL_WORD0003_REAL02_F"])
    assert len(frames) == 2 and "people" in frames[0]


def test_link_label_and_counts(root, capsys):
    idx = ar.index_coords(root)
    assert ar.link_label("NIA_SL_WORD0001_REAL01_F_morpheme.json", idx) == "NIA_SL_WORD0001_REAL01_F"
    assert ar.link_label("NIA_SL_WORD9999_REAL01_F_morpheme.json", idx) is None
    ok, fail = ar.count_links(["NIA_SL_WORD0001_REAL01_F_morpheme.json", "NONE_morpheme.json"], idx)
    assert (ok, fail) == (1, 1)
    out = capsys.readouterr().out
    assert "성공 1개" in out and "실패 1개" in out
    assert "NIA" not in out  # 데이터 이름은 출력하지 않는다


def test_sen_gaps_and_order(tmp_path):
    lab = {"data": [{"attributes": [
        {"name": "장애인", "start": 0.0, "end": 0.5},
        {"name": "등록", "start": 0.9, "end": 1.2},
        {"name": "방법", "start": 1.2, "end": 1.6},
    ]}]}
    (tmp_path / "s1.json").write_text(json.dumps(lab, ensure_ascii=False), encoding="utf-8")
    seqs, gaps = ar.sen_patterns(tmp_path)
    assert seqs == [["장애인", "등록", "방법"]]
    np.testing.assert_allclose(gaps, [0.4, 0.0])


def test_label_items_reads_zip_labels(tmp_path):
    lab = {"data": [{"attributes": [{"name": "충전", "start": 0.1, "end": 0.4}]}]}
    with zipfile.ZipFile(tmp_path / "labels.zip", "w") as z:
        z.writestr("l/NIA_SL_WORD0004_REAL01_F_morpheme.json", json.dumps(lab, ensure_ascii=False))
    seqs, _ = ar.sen_patterns(tmp_path)
    assert seqs == [["충전"]]


def test_capture_npz_roundtrip_shapes(tmp_path):
    from model.landmarks import FrameLandmarks
    from model.capture_store import CaptureRecorder

    rec = CaptureRecorder("충전", "s01", is_question=False, mirrored=False)
    for i in range(12):
        f = FrameLandmarks(width=64, height=48)
        f.pose = np.full((33, 3), 0.5, np.float32)
        f.pose_visibility = np.ones(33, np.float32)
        f.pose_detected = True
        f.right_hand = np.full((21, 3), 0.4, np.float32)
        f.right_hand_detected = True
        rec.add(f, at=i / 15)
    path = rec.save(tmp_path)
    seq, meta = ar.read_capture_npz(path)
    assert seq.pts.shape == (12, K, 2)
    assert meta["word"] == "충전" and meta["speaker"] == "s01"
    assert np.allclose(seq.t, np.arange(12) / 15, atol=1e-5)
