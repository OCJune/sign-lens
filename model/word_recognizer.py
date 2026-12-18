"""실제 단어 인식 진입점(좌표 → 단어). SIGNLENS_MOCK=0일 때 서버가 쓴다.

기준 동작(models/templates/)이 없으면 FileNotFoundError를 낸다. 호출하는 쪽이 retry로 바꾼다.
"""
from __future__ import annotations

import io
import json
import os
import threading
import zipfile
from pathlib import Path

import numpy as np

from model.landmarks import FrameLandmarks
from model.live import frames_to_internal
from model.similarity import SimilarityRecognizer, retry_result

_recognizer: SimilarityRecognizer | None = None
_lock = threading.Lock()


def get_recognizer() -> SimilarityRecognizer:
    """기준 동작을 처음 쓸 때 읽는다. 테스트에서는 set_recognizer로 바꿔 끼운다."""
    global _recognizer
    with _lock:
        if _recognizer is None:
            _recognizer = SimilarityRecognizer.load()
        return _recognizer


def set_recognizer(rec: SimilarityRecognizer | None) -> None:
    global _recognizer
    with _lock:
        _recognizer = rec


def recognize_frames(frames: list[FrameLandmarks]) -> dict:
    """한 단어 구간의 좌표를 인식한다. 손이 없거나 너무 멀면 추측하지 않고 retry."""
    if not frames:
        return retry_result(0.0)
    xy, valid = frames_to_internal(frames)
    return get_recognizer().recognize(xy, valid)


# ---------------------------------------------------------------- 모드 선택: dtw | model | ensemble
#
# SIGNLENS_RECOGNIZER: dtw(기본, 기존 기준 동작) | model(Conformer 판정) | ensemble(둘의 합의)
# model과 ensemble은 SIGNLENS_SIGN_MODEL_DIR(기본 models/sign_model/)의 zip을 읽는다.
# zip이 없거나 읽지 못하면 dtw로 대신하고 로그를 한 줄만 남긴다.
# 아래 판정 함수들은 torch 없이 동작한다(테스트 가능).

RECOGNIZER_MODES = ("dtw", "model", "ensemble", "agree")
DEFAULT_SIGN_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "sign_model"
PROTO_MIN_COS = 0.6  # decision.json에 min_proto_cos가 없을 때 쓰는 임시 값. 측정으로 정한 값이 아니다.

_sign_model = None
_sign_error: str | None = None
_warned = False


def recognizer_mode() -> str:
    value = os.getenv("SIGNLENS_RECOGNIZER", "dtw").strip().lower()
    return value if value in RECOGNIZER_MODES else "dtw"


def sign_model_dir() -> Path:
    env = os.getenv("SIGNLENS_SIGN_MODEL_DIR")
    return Path(env) if env else DEFAULT_SIGN_MODEL_DIR


def _has_run(mask: np.ndarray, n: int) -> bool:
    run = 0
    for v in mask:
        run = run + 1 if v else 0
        if run >= n:
            return True
    return False


def judge_probs(probs, classes, other: str, min_prob: float, min_margin: float) -> dict:
    """확률 판정. 1등이 '기타'이거나, 1등 확률이 min_prob 미만이거나, 1등과 2등 차이가 min_margin 미만이면 retry."""
    p = np.asarray(probs, np.float64)
    order = np.argsort(-p)
    top = int(order[0])
    conf = float(p[top])
    second = float(p[order[1]]) if len(p) > 1 else 0.0
    word = classes[top]
    if word == other or conf < min_prob or conf - second < min_margin:
        return retry_result(conf)
    return {"status": "ok", "word": word, "confidence": round(conf, 4), "is_question": False}


def ensemble_decide(judged: dict, dtw: dict, proto_word: str, proto_ok: bool) -> dict:
    """모델 판정이 ok면 그대로. 아니면 대표 임베딩의 최근접 단어와 DTW 결과가 같고 둘 다 기준을 넘을 때만 ok."""
    if judged.get("status") == "ok":
        return dict(judged)
    if dtw.get("status") == "ok" and proto_ok and proto_word == dtw.get("word"):
        return {"status": "ok", "word": dtw["word"], "confidence": dtw["confidence"], "is_question": False}
    return retry_result(judged.get("confidence", 0.0))


def agree_decide(judged: dict, dtw: dict) -> dict:
    """모델과 DTW가 모두 ok이고 단어가 같을 때만 ok. 확률은 낮은 쪽을 쓴다."""
    if judged.get("status") == "ok" and dtw.get("status") == "ok" and judged["word"] == dtw["word"]:
        return {**judged, "confidence": min(judged["confidence"], dtw["confidence"])}
    return retry_result(min(judged.get("confidence", 0.0), dtw.get("confidence", 0.0)))


def templates_ready() -> bool:
    try:
        get_recognizer()
        return True
    except Exception:
        return False


def pause_cut(state_probs, fps: float = 15.0, pause_prob: float = 0.5, pause_sec: float = 0.6) -> bool:
    """상태 헤드의 멈춤 확률(열 2)이 pause_prob 이상인 상태가 pause_sec 이상 이어지면 True(문장을 끊는다)."""
    p = np.asarray(state_probs, np.float64)
    if p.ndim != 2 or p.shape[1] < 3:
        return False
    return _has_run(p[:, 2] >= pause_prob, int(np.ceil(pause_sec * fps)))


class SignModel:
    """Conformer 판정기. 클래스, 대표 임베딩, 판정 기준(decision.json)을 가진다."""

    def __init__(self, classes, other, net, prototypes, decision: dict, nms_config: dict | None = None):
        self.classes = list(classes)
        self.other = other
        self.net = net
        self.prototypes = np.asarray(prototypes, np.float64)
        self.decision = dict(decision)
        self.nms_config = dict(nms_config or {})

    @classmethod
    def load(cls, folder=None) -> "SignModel":
        import torch

        from model.conformer import ConformerLite
        from model.preprocess_v2 import FEAT_DIM

        folder = Path(folder) if folder else sign_model_dir()
        zips = sorted(folder.glob("*.zip")) if folder.is_dir() else []
        if not zips:
            raise FileNotFoundError(f"기준 모델 zip이 없다: {folder}")
        with zipfile.ZipFile(zips[0]) as z:
            ckpt = torch.load(io.BytesIO(z.read("model.pt")), map_location="cpu", weights_only=True)
            label = json.loads(z.read("label_map.json").decode("utf-8"))
            with np.load(io.BytesIO(z.read("prototypes.npz")), allow_pickle=False) as pz:
                protos = pz["emb"]
            decision = json.loads(z.read("decision.json").decode("utf-8"))
            nms_config = json.loads(z.read("nms_config.json").decode("utf-8")) if "nms_config.json" in z.namelist() else {}
        cfg = ckpt["model_cfg"]
        if cfg["input_dim"] != FEAT_DIM:
            raise ValueError("모델 입력 크기가 전처리 v2와 다르다. 노트북과 저장소의 preprocess_v2를 맞춘다")
        net = ConformerLite(**cfg)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return cls(label["classes"], label.get("other", "기타"), net, protos, decision, nms_config)

    def judge(self, seq) -> dict:
        import torch

        from model.preprocess_v2 import extract

        feats = extract(seq)
        x = torch.from_numpy(feats.hands_body)[None]
        mask = torch.ones(1, x.shape[1], dtype=torch.bool)
        with torch.no_grad():
            logits, emb, state = self.net(x, mask)
        probs = torch.softmax(logits, dim=-1)[0].numpy()
        sims = self.prototypes @ emb[0].numpy()
        j = int(np.argmax(sims))
        proto_min = float(self.decision.get("min_proto_cos", PROTO_MIN_COS))
        judged = judge_probs(probs, self.classes, self.other,
                             float(self.decision["min_prob"]), float(self.decision["min_margin"]))
        return {
            "judged": judged,
            "proto_word": self.classes[j],
            "proto_ok": self.classes[j] != self.other and float(sims[j]) >= proto_min,
            "face": feats.face,
            "face_ok": feats.face_ok,
            "state": torch.softmax(state, dim=-1)[0].numpy(),
        }


def get_sign_model() -> SignModel:
    """판정기를 처음 쓸 때 읽는다. 읽지 못한 이유는 기록해 두고 다시 시도하지 않는다."""
    global _sign_model, _sign_error
    with _lock:
        if _sign_model is None:
            if _sign_error is not None:
                raise RuntimeError(_sign_error)
            try:
                _sign_model = SignModel.load()
            except Exception as e:
                _sign_error = str(e)
                raise
        return _sign_model


def _fallback_dtw(frames: list[FrameLandmarks], reason) -> dict:
    global _warned
    if not _warned:
        print(f"기준 모델을 쓸 수 없어 DTW로 대신합니다: {reason}")
        _warned = True
    return recognize_frames(frames)


def _dtw_or_retry(frames: list[FrameLandmarks]) -> dict:
    try:
        return recognize_frames(frames)
    except Exception:
        return retry_result(0.0)


def recognize_word(frames: list[FrameLandmarks], times: list[float]) -> dict:
    """한 단어 구간의 좌표와 도착 시각을 받아 인식한다. 모드에 따라 dtw, model, ensemble로 판정한다."""
    mode = recognizer_mode()
    if mode == "dtw":
        return recognize_frames(frames)
    try:
        model = get_sign_model()
    except Exception as e:
        return _fallback_dtw(frames, e)
    from model import nms
    from model.preprocess_v2 import PreprocessError, from_mediapipe

    try:
        out = model.judge(from_mediapipe(frames, times))
    except PreprocessError:
        return retry_result(0.0)
    if mode == "model" or (mode == "agree" and not templates_ready()):
        result = dict(out["judged"])
    elif mode == "agree":
        result = agree_decide(out["judged"], _dtw_or_retry(frames))
    else:
        result = ensemble_decide(out["judged"], _dtw_or_retry(frames), out["proto_word"], out["proto_ok"])
    if result["status"] == "ok":
        result["is_question"] = bool(nms.analyze(out["face"], out["face_ok"], [], config=getattr(model, "nms_config", None))["is_question"])
    return result


def preload_sign_model() -> None:
    """서버 시작 때 판정기를 미리 읽고, 실제로 쓰는 방식을 한 줄로 알린다."""
    mode, has_dtw, has_model = recognizer_mode(), templates_ready(), False
    if mode != "dtw":
        try:
            get_sign_model()
            has_model = True
        except Exception as e:
            print(f"기준 모델 준비 실패(DTW로 대신합니다): {e}")
    used = mode if has_model else "dtw"
    if used in ("ensemble", "agree") and not has_dtw:
        used = "model"
    if used == "dtw" and not has_dtw:
        used = "없음(모두 다시 입력 요청)"
    print(f"인식 방식: 설정 {mode} | 모델 {'있음' if has_model else '없음'} | 기준 동작 {'있음' if has_dtw else '없음'} | 실제 사용 {used}")
