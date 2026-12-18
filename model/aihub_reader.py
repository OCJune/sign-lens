"""AI 허브 「수어 영상」과 촬영 도구 npz 읽기.

- 압축이 풀린 JSON 폴더와 zip 파일을 둘 다 읽는다. zip은 풀지 않고 zipfile로 순서대로 읽는다.
- 하위 폴더 깊이는 가정하지 않고 재귀로 찾는다.
- 데이터 내용은 출력하지 않는다. 연결 성공과 실패 개수만 출력한다.
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from model.landmarks import FrameLandmarks
from model.preprocess_v2 import Seq, from_mediapipe

FRAME_RE = re.compile(r"^(?P<video>.+)_(?P<frame>\d+)_keypoints\.json$")
# 각도 표시(예: _F_, _L_). 손 모양 이름의 _SL, _REAL 같은 것과 구분하려고 목록으로 제한한다.
ANGLE_RE = re.compile(r"_(?P<angle>FL|FR|LU|LD|RU|RD|F|L|R|U|D)(?=[_.]|$)")
LABEL_SUFFIX_RE = re.compile(r"(_morpheme|_label)$")
SPEAKER_RE = re.compile(r"REAL\d+")

Source = tuple  # ("file", 경로) 또는 ("zip", zip경로, 멤버 이름)


def _walk(root: Path, suffix: str):
    """root 아래의 파일을 재귀로 찾는다. suffix는 소문자 확장자(.json, .zip).
    AI 허브가 나눠 준 zip이 한 조각(.zip.part0)뿐이면 그대로 zip으로 읽는다."""
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        name = p.name.lower()
        if name.endswith(suffix) or (suffix == ".zip" and name.endswith(".zip.part0") and zipfile.is_zipfile(p)):
            yield p


def index_coords(root) -> dict[str, list[Source]]:
    """영상 이름 -> 프레임 원본 목록(프레임 번호 순). 폴더의 JSON과 zip 안의 JSON을 모두 찾는다."""
    index: dict[str, list[tuple[int, Source]]] = defaultdict(list)
    for p in _walk(root, ".json"):
        m = FRAME_RE.match(p.name)
        if m:
            index[m["video"]].append((int(m["frame"]), ("file", str(p))))
    for z in _walk(root, ".zip"):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                base = name.rsplit("/", 1)[-1]
                m = FRAME_RE.match(base)
                if m and not name.endswith("/"):
                    index[m["video"]].append((int(m["frame"]), ("zip", str(z), name)))
    return {k: [src for _, src in sorted(v, key=lambda x: x[0])] for k, v in index.items()}


def front_only(index: dict[str, list[Source]]) -> dict[str, list[Source]]:
    """영상 이름에 각도 표시가 하나라도 있으면 F(정면)만 남긴다. 표시가 없으면 전부 정면으로 본다."""
    def angle(name: str):
        m = ANGLE_RE.search(name)
        return m["angle"] if m else None

    if not any(angle(k) for k in index):
        return index
    return {k: v for k, v in index.items() if angle(k) == "F"}


def load_frames(sources: list[Source]) -> list[dict]:
    """프레임 원본 목록을 JSON 객체 목록으로 읽는다. 같은 zip은 한 번만 연다."""
    out: list[dict] = []
    zips: dict[str, zipfile.ZipFile] = {}
    try:
        for src in sources:
            if src[0] == "file":
                with open(src[1], encoding="utf-8") as f:
                    out.append(json.load(f))
            else:
                zf = zips.setdefault(src[1], zipfile.ZipFile(src[1]))
                with zf.open(src[2]) as f:
                    out.append(json.load(f))
    finally:
        for zf in zips.values():
            zf.close()
    return out


def iter_label_objects(root):
    """라벨 JSON을 (줄기 이름, 객체)로 돌려준다. 폴더와 zip을 모두 읽는다. 프레임 파일은 건너뛴다."""
    for p in _walk(root, ".json"):
        if FRAME_RE.match(p.name):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                yield p.stem, json.load(f)
        except (OSError, ValueError):
            continue
    for z in _walk(root, ".zip"):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                base = name.rsplit("/", 1)[-1]
                if not base.lower().endswith(".json") or FRAME_RE.match(base):
                    continue
                try:
                    with zf.open(name) as f:
                        yield Path(base).stem, json.load(f)
                except (OSError, ValueError):
                    continue


def label_items(obj) -> list[dict]:
    """라벨 객체에서 data[].attributes[]의 name, start, end를 시작 시각 순으로 뽑는다."""
    items = []
    for d in obj.get("data", []) if isinstance(obj, dict) else []:
        for a in d.get("attributes", []) if isinstance(d, dict) else []:
            name = a.get("name") if isinstance(a, dict) else None
            if isinstance(name, str) and name.strip():
                items.append({"word": name.strip(), "start": float(a.get("start", d.get("start", 0.0))), "end": float(a.get("end", d.get("end", 0.0)))})
    return sorted(items, key=lambda x: x["start"])


def link_label(label_path, coord_index: dict) -> str | None:
    """라벨 파일 이름 줄기(_morpheme 같은 꼬리 제외)와 같은 영상 이름이 있으면 그 이름을 돌려준다. 없으면 None."""
    stem = LABEL_SUFFIX_RE.sub("", Path(str(label_path)).name.rsplit(".", 1)[0])
    return stem if stem in coord_index else None


def count_links(label_paths, coord_index: dict) -> tuple[int, int]:
    """연결 성공과 실패 개수만 출력한다."""
    ok = sum(link_label(p, coord_index) is not None for p in label_paths)
    fail = len(label_paths) - ok
    print(f"라벨-좌표 연결: 성공 {ok}개, 실패 {fail}개")
    return ok, fail


def sen_patterns(root) -> tuple[list[list[str]], np.ndarray]:
    """문장 라벨(SEN)에서 단어 순서와 단어 사이 간격(초)만 뽑는다. 좌표는 쓰지 않는다."""
    seqs: list[list[str]] = []
    gaps: list[float] = []
    for _, obj in iter_label_objects(root):
        items = label_items(obj)
        if not items:
            continue
        seqs.append([i["word"] for i in items])
        for a, b in zip(items, items[1:]):
            gap = b["start"] - a["end"]
            if gap >= 0:
                gaps.append(gap)
    return seqs, np.asarray(gaps, np.float64)


def read_capture_frames(path, *, fps_default: float = 15.0):
    """촬영 npz를 FrameLandmarks 목록으로 바꾼다. 반환: (프레임 목록, 시각 배열, 메타). motion.py 추적기에 넘길 때 쓴다."""
    """촬영 도구 npz(model/capture_store.py 형식)를 Seq로 바꾼다. 시각 배열 t가 없으면 fps_default로 만든다."""
    with np.load(path, allow_pickle=False) as z:
        pose = z["pose"]
        T = pose.shape[0]
        w, h = int(z["img_w"]), int(z["img_h"])
        mirrored = bool(z["mirrored"])
        t = z["t"] if "t" in z.files else np.arange(T, dtype=np.float32) / fps_default
        frames = []
        for i in range(T):
            f = FrameLandmarks(width=w, height=h)
            f.pose = pose[i, :, :3].astype(np.float32)
            f.pose_visibility = pose[i, :, 3].astype(np.float32)
            f.pose_detected = bool(z["pose_ok"][i])
            f.left_hand = z["left_hand"][i].astype(np.float32)
            f.right_hand = z["right_hand"][i].astype(np.float32)
            f.left_hand_detected = bool(z["hand_ok"][i, 0])
            f.right_hand_detected = bool(z["hand_ok"][i, 1])
            f.face = z["face"][i].astype(np.float32)
            f.face_detected = bool(z["face_ok"][i])
            frames.append(f)
        meta = {
            "word": str(z["word"]),
            "speaker": str(z["speaker"]),
            "is_question": bool(z["is_question"]),
            "sentence_type": str(z["sentence_type"]) if "sentence_type" in z.files else "declarative",
            "mirrored": mirrored,
        }
    return frames, np.asarray(t, np.float32), meta


def read_capture_npz(path, *, fps_default: float = 15.0) -> tuple[Seq, dict]:
    """촬영 npz를 Seq로 바꾼다. 반환: (Seq, 메타)."""
    frames, t, meta = read_capture_frames(path, fps_default=fps_default)
    return from_mediapipe(frames, t, mirrored=meta["mirrored"]), meta
