"""data/capture의 좌표로 단어별 기준 동작을 만든다. torch와 AI 허브 데이터는 쓰지 않는다.

실행(저장소 루트):
  python -m model.build_templates --exclude-speaker s04

- 평가용 화자는 --exclude-speaker로 받아 기준 동작과 임계값 결정에서 모두 뺀다(여러 번 쓸 수 있다).
- 거리 임계값은 남은 화자를 한 명씩 빼고 나머지로 만든 기준 동작에 맞혀 보는 방식으로 정한다.
- 단어당 기준 동작은 --max-templates개까지만 둔다(많을수록 응답이 느려진다). 다른 기준 동작과
  평균 거리가 가까운 것부터, 화자가 고르게 섞이도록 고른다.
- 결과는 models/templates/(커밋 금지)에 저장한다. 화면에는 개수와 정확도만 출력한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from model import preprocess as pp
from model.similarity import OTHER, SimilarityRecognizer, dtw_distance

MARGIN_RATIO = 0.95  # 임시 값. 측정으로 정한 값이 아니다.


def load_recordings(root: Path, exclude: set[str], config: dict, seconds: list[float] | None = None
                    ) -> tuple[list[tuple[str, str, np.ndarray]], int]:
    """(단어, 화자, 특징) 목록과 전처리에 실패해 건너뛴 개수. 제외 화자의 파일은 열지 않는다.

    seconds를 넘기면 손이 보인 구간의 길이(초)를 담아 준다.
    """
    items, skipped = [], 0
    for path in sorted(Path(root).glob("*/*.npz")):
        speaker = path.stem.split("_")[0]
        if speaker in exclude:
            continue
        try:
            xy, valid, meta = pp.load_capture_npz(path)
            if meta["speaker"] in exclude:
                continue
            if "+" in meta["word"]:  # 문장 촬영은 단어 기준 동작이 아니다
                continue
            items.append((meta["word"], meta["speaker"], pp.preprocess(xy, valid, config)))
            if seconds is not None and meta["fps"] > 0:
                hands = valid[:, pp.L_HAND].any(axis=1) | valid[:, pp.R_HAND].any(axis=1)
                seconds.append(float(hands.sum()) / meta["fps"])
        except (pp.PreprocessError, ValueError, KeyError):
            skipped += 1
    return items, skipped


def select_templates(items: list[tuple[str, str, np.ndarray]], max_per_word: int) -> dict[str, np.ndarray]:
    """단어마다 max_per_word개. 같은 단어의 다른 동작들과 평균 거리가 가까운 순서로, 화자를 번갈아 고른다."""
    by_word: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for word, speaker, feat in items:
        by_word[word].append((speaker, feat))
    out = {}
    for word, recs in by_word.items():
        n = len(recs)
        if n > max_per_word:
            score = np.zeros(n)
            for i in range(n):
                score[i] = np.mean([dtw_distance(recs[i][1], recs[j][1]) for j in range(n) if j != i])
        else:
            score = np.zeros(n)
        queues: dict[str, list[int]] = defaultdict(list)
        for i in np.argsort(score, kind="stable"):
            queues[recs[i][0]].append(int(i))
        picked: list[int] = []
        while len(picked) < min(max_per_word, n):
            for sp in sorted(queues):
                if queues[sp] and len(picked) < max_per_word:
                    picked.append(queues[sp].pop(0))
        out[word] = np.stack([recs[i][1] for i in picked])
    return out


def leave_one_speaker_out(items, max_per_word: int, config: dict) -> dict:
    """화자를 한 명씩 빼고 맞혀 본다. 맞힌 것의 거리 분포로 임계값을 정한다."""
    speakers = sorted({s for _, s, _ in items})
    correct_d, hits, total = [], 0, 0
    per_word: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for held in speakers:
        train = [it for it in items if it[1] != held]
        test = [it for it in items if it[1] == held]
        tpl = select_templates(train, max_per_word)
        for word, _, feat in test:
            if word not in tpl:
                continue
            d = {w: min(dtw_distance(feat, t) for t in ts) for w, ts in tpl.items()}
            best = min(d, key=d.get)
            total += 1
            per_word[word][1] += 1
            if best == word:
                hits += 1
                per_word[word][0] += 1
                if word != OTHER:  # 여러 동작이 섞인 "기타"로 임계값이 느슨해지지 않게 한다
                    correct_d.append(d[best])
    if not correct_d:
        raise SystemExit("임계값을 정할 수 없다: 한 명씩 빼고 맞힌 동작이 하나도 없다. 화자와 촬영 수를 늘린다")
    # 한 명씩 빼고 맞힌 동작 중 가장 먼 거리의 1.2배. 처음 보는 화자의 동작이 문턱에서 잘리지 않게 한다.
    threshold = float(max(correct_d) * 1.2)
    return {"threshold": threshold, "speakers": speakers, "hits": hits, "total": total,
            "per_word": {w: tuple(v) for w, v in per_word.items()}}


def build(data_dir: Path, out_dir: Path, exclude: set[str], max_per_word: int = 6) -> dict:
    # 손이 보이는 구간 앞뒤의 대기 프레임을 남기지 않는다. 실시간 구간은 움직임이 시작될 때부터
    # 잘려서 들어오므로, 앞뒤 여유 프레임 수가 달라도 같은 특징이 나와야 한다.
    config = {**pp.DEFAULT_CONFIG, "trim_margin": 0}
    seconds: list[float] = []
    items, skipped = load_recordings(data_dir, exclude, config, seconds)
    if not items:
        raise SystemExit(f"촬영 좌표가 없다: {data_dir}. /capture/record.html로 촬영한다(제외 화자: {sorted(exclude)})")
    speakers = sorted({s for _, s, _ in items})
    if len(speakers) < 2:
        raise SystemExit(f"화자가 {len(speakers)}명뿐이라 거리 임계값을 정할 수 없다(한 명씩 빼고 맞히려면 2명 이상 필요)")
    loso = leave_one_speaker_out(items, max_per_word, config)
    templates = select_templates(items, max_per_word)
    out_dir.mkdir(parents=True, exist_ok=True)
    words = sorted(templates)
    np.savez_compressed(out_dir / "templates.npz", **{f"t{i}": templates[w] for i, w in enumerate(words)})
    report = {
        "words": words, "metric": "dtw", "threshold": loso["threshold"], "margin_ratio": MARGIN_RATIO,
        "typical_seconds": round(float(np.median(seconds)), 3) if seconds else 1.2,
        "excluded_speakers": sorted(exclude), "speakers": speakers, "max_templates": max_per_word,
        "templates_per_word": {w: int(len(templates[w])) for w in words},
        "recordings": len(items), "skipped": skipped,
        "loso": {"hits": loso["hits"], "total": loso["total"], "per_word": loso["per_word"]},
    }
    (out_dir / "similarity_config.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "preprocess_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    SimilarityRecognizer.load(out_dir)  # 저장한 파일을 다시 읽어 확인한다
    return report


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=root / "data" / "capture")
    ap.add_argument("--out", type=Path, default=root / "models" / "templates")
    ap.add_argument("--exclude-speaker", action="append", default=[], metavar="CODE",
                    help="평가용 화자 코드(예: s04). 기준 동작과 임계값 결정에서 뺀다")
    ap.add_argument("--max-templates", type=int, default=6, help="단어당 기준 동작 수 상한")
    args = ap.parse_args(argv)
    if not args.exclude_speaker:
        print("경고: --exclude-speaker가 없다. 평가용 화자가 섞이면 평가가 부풀려진다", file=sys.stderr)
    r = build(args.data_dir, args.out, set(args.exclude_speaker), args.max_templates)
    print(f"단어 {len(r['words'])}개 {r['words']} | 촬영 {r['recordings']}개(건너뜀 {r['skipped']}) | 화자 {r['speakers']} | 제외 {r['excluded_speakers']}")
    print(f"단어당 기준 동작 {r['templates_per_word']} | 거리 임계값 {r['threshold']:.4f}")
    h = r["loso"]
    print(f"한 명씩 빼고 맞히기: {h['hits']}/{h['total']} 단어별 {h['per_word']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
