"""평가용 화자의 촬영 좌표로 단어 정확도, 대본 문장의 WER과 전체 일치율, 응답 시간을 잰다.

실행(저장소 루트):
  python eval/evaluate_real.py --speaker s04 [--segment pause|window] [--repeat 5]

- 기준 동작은 먼저 python -m model.build_templates --exclude-speaker s04 로 만든다.
  기준 동작에 평가용 화자가 들어 있으면 멈춘다(평가가 부풀려지기 때문이다).
- 평가용 화자의 좌표(data/capture/*/s04_*.npz)가 없으면 수치를 만들지 않고 "측정 못 함"으로 끝낸다.
- 문장 평가는 단어 촬영을 대본 순서로 이어 붙여 실제 대화 처리(server/conversation.py)에 촬영 속도로 흘려 넣는
  재생 평가다. 사람이 이어서 말한 문장의 측정이 아니므로, 발표용 수치는 기기로 직접 해 본 결과와 구분해서 쓴다.
- 응답 시간은 마지막으로 손이 움직인 프레임부터 문장 이벤트까지다. 문장 끝을 기다리는 시간(SIGNLENS_SENTENCE_PAUSE)이 들어 있다.
- 프레임과 영상은 쓰지 않는다. 저장된 좌표만 읽고 결과는 개수와 비율만 출력한다.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["SIGNLENS_MOCK"] = "0"

import numpy as np  # noqa: E402

import model.word_recognizer as wr  # noqa: E402
import server.extract as ex  # noqa: E402
from model import preprocess as pp  # noqa: E402
from model.landmarks import FrameLandmarks  # noqa: E402
from model.similarity import SimilarityRecognizer  # noqa: E402
from server.conversation import Conversation  # noqa: E402


def frames_from_npz(path: Path) -> tuple[list[FrameLandmarks], float, str]:
    """촬영 좌표 → 실시간 프레임과 같은 형태(좌우 반전 없음). (프레임들, fps, 단어)."""
    with np.load(path, allow_pickle=False) as z:
        pose, lh, rh = z["pose"].copy(), z["left_hand"].copy(), z["right_hand"].copy()
        if bool(z["mirrored"]):  # 반전해서 찍은 파일은 되돌려 실시간 경로와 맞춘다
            pose[..., 0], lh[..., 0], rh[..., 0] = 1 - pose[..., 0], 1 - lh[..., 0], 1 - rh[..., 0]
        out = []
        for t in range(pose.shape[0]):
            f = FrameLandmarks(width=int(z["img_w"]), height=int(z["img_h"]))
            f.pose, f.pose_visibility, f.pose_detected = pose[t, :, :3], pose[t, :, 3], bool(z["pose_ok"][t])
            f.left_hand, f.right_hand = lh[t], rh[t]
            f.left_hand_detected, f.right_hand_detected = bool(z["hand_ok"][t, 0]), bool(z["hand_ok"][t, 1])
            out.append(f)
        return out, float(z["fps"]) or 15.0, str(z["word"])


def idle_like(f: FrameLandmarks, n: int) -> list[FrameLandmarks]:
    out = []
    for _ in range(n):
        g = FrameLandmarks(width=f.width, height=f.height)
        g.pose, g.pose_visibility, g.pose_detected = f.pose, f.pose_visibility, f.pose_detected
        out.append(g)
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def word_accuracy(rec: SimilarityRecognizer, files: list[Path]) -> dict:
    per: dict[str, list[int]] = {}
    times = []
    retry = 0
    other = [0, 0]  # "기타" 동작: 걸러 낸 수, 전체
    for p in files:
        xy, valid, meta = pp.load_capture_npz(p)
        if "+" in meta["word"]:
            continue
        t0 = time.perf_counter()
        res = rec.recognize(xy, valid)
        times.append(time.perf_counter() - t0)
        if meta["word"] == "기타":
            other[0] += res["status"] != "ok"
            other[1] += 1
            continue
        hit = res["status"] == "ok" and res["word"] == meta["word"]
        retry += res["status"] != "ok"
        per.setdefault(meta["word"], [0, 0])
        per[meta["word"]][0] += hit
        per[meta["word"]][1] += 1
    hits, total = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    return {"hits": hits, "total": total, "retry": retry, "per_word": per, "other": other, "ms": float(np.mean(times) * 1000)}


async def replay_sentence(words: list[str], takes: dict[str, list[Path]], k: int, segment: str) -> dict | None:
    """단어 촬영을 대본 순서로 이어 붙여 대화 처리에 촬영 속도로 흘려 넣는다."""
    os.environ["SIGNLENS_SEGMENT"] = segment
    frames: list[FrameLandmarks] = []
    fps = 15.0
    for i, w in enumerate(words):
        paths = takes.get(w)
        if not paths:
            return None
        f, fps, _ = frames_from_npz(paths[k % len(paths)])
        hand = [x for x in f if x.left_hand_detected or x.right_hand_detected]
        if not hand:
            return None
        frames += hand  # 손이 보인 구간만 이어 붙인다
        if segment == "pause" and i < len(words) - 1:
            frames += idle_like(hand[-1], int(0.7 * fps))  # 단어 사이 짧은 멈춤(기본 단어 경계보다 길게)
    frames += idle_like(frames[-1], int(2.5 * fps))
    last_move = max(i for i, x in enumerate(frames) if x.left_hand_detected or x.right_hand_detected)

    events: list[tuple[str, float, dict]] = []

    async def emit(msg):
        events.append((msg["type"], time.monotonic(), msg))

    ex.process_frame = lambda jpeg: frames[int(jpeg)]
    ex.max_pending = lambda: 100000
    conv = Conversation(emit)
    await conv.signal({"type": "conversation_start"})
    t_last = 0.0
    for i in range(len(frames)):
        conv.frame(str(i).encode())
        if i == last_move:
            t_last = time.monotonic()
        await asyncio.sleep(1 / fps)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not any(e[0] == "state" and e[2]["state"] == "confirming" for e in events):
        if any(e[0] == "utterance" and e[2]["status"] != "ok" for e in events):
            break
        await asyncio.sleep(0.05)
    await conv.signal({"type": "conversation_end"})
    utt = next((e for e in events if e[0] == "utterance"), None)
    sen = next((e for e in events if e[0] == "sentence"), None)
    got = [w["word"] for w in utt[2]["words"]] if utt else []
    return {"got": got, "sentence_s": (sen[1] - t_last) if sen else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", default="s04")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "capture")
    ap.add_argument("--templates", type=Path, default=ROOT / "models" / "templates")
    ap.add_argument("--script", type=Path, default=ROOT / "eval" / "demo_script.json")
    ap.add_argument("--segment", choices=["pause", "window"], default="pause")
    ap.add_argument("--repeat", type=int, default=5, help="문장마다 되풀이 횟수(촬영 회차를 돌려 쓴다)")
    args = ap.parse_args()

    files = sorted(args.data_dir.glob(f"*/{args.speaker}_*.npz")) if args.data_dir.is_dir() else []
    if not files:
        print(f"측정 못 함: 평가용 화자 {args.speaker}의 촬영 좌표가 없다({args.data_dir}). 수치를 만들지 않는다.")
        return 2
    cfg = args.templates / "similarity_config.json"
    if not cfg.exists():
        print(f"측정 못 함: 기준 동작이 없다({args.templates}). python -m model.build_templates --exclude-speaker {args.speaker}")
        return 2
    info = json.loads(cfg.read_text(encoding="utf-8"))
    if args.speaker not in info.get("excluded_speakers", []) or args.speaker in info.get("speakers", []):
        print(f"멈춤: 기준 동작에 평가용 화자 {args.speaker}가 섞였을 수 있다. --exclude-speaker {args.speaker}로 다시 만든다.")
        return 3
    rec = SimilarityRecognizer.load(args.templates)
    wr.set_recognizer(rec)

    acc = word_accuracy(rec, files)
    print(f"[단어] 화자 {args.speaker} {acc['total']}개 중 {acc['hits']}개 일치({acc['hits'] / acc['total']:.1%}), "
          f"다시 입력 {acc['retry']}개, 단어 하나 인식 평균 {acc['ms']:.0f}ms (이 노트북, 단어 {len(acc['per_word'])}개)")
    if acc["other"][1]:
        print(f"  기타 동작을 걸러 냄: {acc['other'][0]}/{acc['other'][1]}")
    print("  단어별:", {w: f"{h}/{n}" for w, (h, n) in sorted(acc["per_word"].items())})

    takes: dict[str, list[Path]] = {}
    for p in files:
        takes.setdefault(p.parent.name, []).append(p)
    script = json.loads(args.script.read_text(encoding="utf-8"))
    errs = refs = exact = runs = 0
    times = []
    for scene in script:
        for k in range(args.repeat):
            r = asyncio.run(replay_sentence(scene["words"], takes, k, args.segment))
            if r is None:
                print(f"  장면 {scene['scene']}: 평가용 화자의 단어 촬영이 부족해 건너뜀")
                break
            runs += 1
            refs += len(scene["words"])
            errs += edit_distance(scene["words"], r["got"])
            exact += r["got"] == scene["words"]
            if r["sentence_s"] is not None:
                times.append(r["sentence_s"])
    if runs:
        print(f"[문장 재생, {args.segment}] {runs}회 | 단어 오류율(WER) {errs / refs:.1%} | 전체 일치 {exact}/{runs}"
              f" | 마지막 동작→문장 {np.mean(times):.2f}초(최대 {max(times):.2f}초, n={len(times)})" if times else
              f"[문장 재생, {args.segment}] {runs}회 | WER {errs / refs:.1%} | 전체 일치 {exact}/{runs} | 문장 이벤트 없음")
        print("  재생 평가다: 단어를 따로 촬영해 이어 붙였고 문장 끝 대기 시간이 들어 있다. 기기로 직접 말한 결과와 구분해서 쓴다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
