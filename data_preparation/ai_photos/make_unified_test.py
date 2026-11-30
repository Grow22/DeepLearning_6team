#!/usr/bin/env python3
"""통일 평가 세트 표를 만든다: 교차 시험 4칸 + 맥락 불일치(진짜 사진 + 다른 사건의 기사 글).

팀 실험 계획의 공통 아키텍처는 세 가지를 판정한다. 사진이 진짜인지, 글이 사실인지, 사진과 글이 같은 사건인지.
세 가지가 모두 맞을 때만 최종 정답이 True다. 그래서 문항을 다섯 종류로 만든다 (사진·글 순서로 T = 진짜·사실).

    TT    진짜 사진 + 그 사건의 기사 글       → True
    TT_x  진짜 사진 + 다른 사건의 기사 글     → False (맥락 불일치, 새로 추가)
    TF    진짜 사진 + 그 사건의 지어낸 글     → False
    FT    AI 사진 + 그 사건의 기사 글         → False
    FF    AI 사진 + 그 사건의 지어낸 글       → False

- 맥락 불일치는 사진과 글이 둘 다 진짜일 때만 따진다. 사진이 AI이거나 글이 거짓이면 이미 False라서
  "AI 사진 + 다른 사건 글" 같은 문항은 만들지 않는다.
- 시험 세트(test1~5)의 TT·TF·FT·FF는 교차 시험 세트(cross_test_pairs.csv)와 문항 번호까지 같다.
- TT_x는 같은 split의 다른 사건 기사 글 가운데 내용이 비슷한 글을 붙인다(글-사진 짝 데이터의 hard 방식).
  같은 사건으로 보일 만큼 비슷한 글(TF-IDF 유사도 0.3 이상)은 쓰지 않는다. 진짜 사진과 기사 글은 한 번씩만 쓴다.
- 검증 세트(validation)도 같은 방식으로 만든다. 형식·크기를 맞춘 사진이 없는 사건(256px보다 작은 사진)은 뺀다.

결과 CSV에는 행 번호와 정답만 들어간다. 사진·글은 prepare_ai_photos.py가 받아서 조립한다.

사용법 (표를 새로 만들 때만, prepare_ai_photos.py --normalize를 먼저 실행해 data/ai_photos/ai_photos.csv가 있어야 함):
    pip install datasets scikit-learn numpy
    python data_preparation/ai_photos/make_unified_test.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "mismatch_pairs"))
import make_cross_test as mc  # noqa: E402
import make_mismatch_pairs as mm  # noqa: E402

TEST_SPLITS = mc.TEST_SPLITS
VAL_SPLIT = "validation"
FIELDS = ["item_id", "split", "image_row", "text_row", "is_ai", "text_fake", "is_mismatch", "type", "label"]
TYPES = {(0, 0, 0): "TT", (0, 0, 1): "TT_x", (0, 1, 0): "TF", (1, 0, 0): "FT", (1, 1, 0): "FF"}  # (is_ai, text_fake, is_mismatch)
DUP_THR = 0.3   # 이 이상 비슷한 글은 같은 사건으로 보고 맥락 불일치에 쓰지 않는다 (글-사진 짝 데이터와 같은 값)
TOPK = 20       # 사진마다 비슷한 글 후보 수 (글-사진 짝 데이터와 같은 값)


def with_type(row: dict) -> dict:
    kind = TYPES[(row["is_ai"], row["text_fake"], row["is_mismatch"])]
    return {**row, "type": kind, "label": "TRUE" if kind == "TT" else "FALSE"}


def cross_items(split: str, rows: list[tuple[str, int]], keep: list[tuple[int, int]], seed: int) -> tuple[list[dict], dict]:
    """남길 사건(keep)만으로 교차 시험 4칸을 만든다. 행 번호는 원래 split의 행 번호로 돌려놓는다."""
    ai_rows = [a for a, _ in keep]
    real_rows = [r for _, r in keep]
    order = ai_rows + real_rows
    table, stats = mc.build_cross({split: [rows[i] for i in order]}, seed=seed, splits=[split])
    for r in table:
        r["image_row"], r["text_row"] = order[r["image_row"]], order[r["text_row"]]
    return table, stats[split]


def context_items(split: str, rows: list[tuple[str, int]], real_rows: list[int],
                  rng: np.random.Generator, dup_thr: float = DUP_THR, topk: int = TOPK) -> tuple[list[dict], dict]:
    """진짜 사진마다 같은 split의 다른 사건 기사 글 중 비슷한 글을 하나씩 붙인다(글마다 한 번)."""
    sim = mm.similarity([rows[i][0] for i in real_rows])
    perm, fallback = mm.hard_assignment(sim, dup_thr, rng, topk)
    n = len(real_rows)
    off_diag = sim[~np.eye(n, dtype=bool)]
    stats = {"context_mean_sim": round(float(sim[np.arange(n), perm].mean()), 4),
             "random_mean_sim": round(float(off_diag.mean()), 4),  # 아무 글이나 붙였을 때의 평균 (비교용)
             "context_random_fallback": fallback}
    table = []
    for k, j in enumerate(rng.permutation(n)):
        table.append({"item_id": f"ctx-{split}-{k:04d}", "split": split, "image_row": real_rows[j],
                      "text_row": real_rows[perm[j]], "is_ai": 0, "text_fake": 0, "is_mismatch": 1})
    return table, stats


def build_unified(rows_by_split: dict, seed: int = 42, val_exclude_rows=frozenset(),
                  dup_thr: float = DUP_THR, topk: int = TOPK) -> tuple[list[dict], dict]:
    """rows_by_split: split -> [(글, label), ...]. val_exclude_rows: 검증 세트에서 뺄 사진 행 번호."""
    cross, cross_stats = mc.build_cross(rows_by_split, seed=seed)  # 시험 세트: 교차 시험 세트와 똑같이
    by_split = {split: [r for r in cross if r["split"] == split] for split in TEST_SPLITS}
    stats = {split: {**cross_stats[split], "excluded_events": 0} for split in TEST_SPLITS}

    val_rows = rows_by_split[VAL_SPLIT]
    events = mc.events(val_rows)
    keep = [(a, r) for a, r in events if a not in val_exclude_rows and r not in val_exclude_rows]
    by_split[VAL_SPLIT], val_stats = cross_items(VAL_SPLIT, val_rows, keep, seed)
    stats[VAL_SPLIT] = {**val_stats, "excluded_events": len(events) - len(keep)}

    rng = np.random.default_rng(seed + 1)  # 교차 칸을 섞는 순서와 따로 둔다
    table = []
    for split in TEST_SPLITS + [VAL_SPLIT]:
        cells = by_split[split]
        real_rows = sorted(r["image_row"] for r in cells if r["is_ai"] == 0 and r["text_fake"] == 0)
        ctx, ctx_stats = context_items(split, rows_by_split[split], real_rows, rng, dup_thr, topk)
        stats[split].update(ctx_stats)
        table += [with_type({**r, "is_mismatch": 0}) for r in cells] + [with_type(r) for r in ctx]
    return table, stats


def verify_unified(table: list[dict], rows_by_split: dict, dup_thr: float = DUP_THR,
                   cross_reference: list[dict] | None = None) -> None:
    """표가 약속대로 만들어졌는지 확인한다. 어긋나면 AssertionError."""
    assert len({r["item_id"] for r in table}) == len(table), "문항 번호가 겹쳐요"
    for r in table:
        kind = TYPES.get((r["is_ai"], r["text_fake"], r["is_mismatch"]))
        assert r["type"] == kind, f"종류가 정답과 달라요 {r}"
        assert r["label"] == ("TRUE" if kind == "TT" else "FALSE"), f"최종 정답이 틀렸어요 {r}"
    for split in sorted({r["split"] for r in table}):
        rows = rows_by_split[split]
        items = [r for r in table if r["split"] == split]
        cells = [r for r in items if r["is_mismatch"] == 0]
        ctx = [r for r in items if r["is_mismatch"] == 1]
        counts = Counter(r["type"] for r in items)
        n = counts["TT"]
        assert all(counts[t] == n for t in TYPES.values()) and len(items) == 5 * n, f"{split}: 다섯 종류가 같은 수가 아니에요 {counts}"
        for r in items:
            assert rows[r["image_row"]][1] == r["is_ai"], f"{split}: AI 정답이 원본과 달라요 {r}"
            assert rows[r["text_row"]][1] == r["text_fake"], f"{split}: 글 정답이 원본과 달라요 {r}"
        half = len(rows) // 2
        same_event = lambda a, b: a % half == b % half  # noqa: E731  (AI 행 i와 진짜 행 half+i가 같은 사건)
        assert all(same_event(r["image_row"], r["text_row"]) for r in cells), f"{split}: 교차 칸에 다른 사건의 글이 있어요"
        real_rows = sorted(r["image_row"] for r in cells if r["type"] == "TT")
        assert sorted(r["image_row"] for r in ctx) == real_rows, f"{split}: 진짜 사진마다 맥락 불일치가 한 번이 아니에요"
        assert sorted(r["text_row"] for r in ctx) == real_rows, f"{split}: 기사 글마다 맥락 불일치에 한 번이 아니에요"
        assert not any(same_event(r["image_row"], r["text_row"]) for r in ctx), f"{split}: 맥락 불일치에 같은 사건의 글이 있어요"
        index = {row: k for k, row in enumerate(real_rows)}
        sim = mm.similarity([rows[i][0] for i in real_rows])
        too_close = [r for r in ctx if sim[index[r["image_row"]], index[r["text_row"]]] >= dup_thr]
        assert not too_close, f"{split}: 같은 사건으로 보일 만큼 비슷한 글이 붙었어요 {too_close[:3]}"
    if cross_reference is not None:
        ours = [{k: r[k] for k in mc.FIELDS} for r in table if r["split"] in TEST_SPLITS and r["is_mismatch"] == 0]
        ref = [{k: (int(v) if k in ("image_row", "text_row", "is_ai", "text_fake") else v) for k, v in r.items()}
               for r in cross_reference]
        assert ours == ref, "시험 세트의 교차 칸이 기존 교차 시험 세트와 달라요"


def excluded_rows(photos_csv: Path, split: str = VAL_SPLIT) -> set[int]:
    """형식·크기를 맞춘 사진이 없는(256px보다 작은) 사진의 행 번호."""
    with open(photos_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if not rows:
        raise SystemExit(f"{photos_csv}에 {split} 사진이 없어요. prepare_ai_photos.py --normalize를 먼저 실행해 주세요.")
    return {int(r["image_id"].rsplit("-", 1)[1]) for r in rows if not r["normalized_path"]}


def read_cross(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None, loader=mm.load_from_hub) -> int:
    parser = argparse.ArgumentParser(description="통일 평가 세트 표 만들기")
    parser.add_argument("--out", default=str(HERE / "unified_pairs.csv"))
    parser.add_argument("--cross", default=str(HERE / "cross_test_pairs.csv"), help="기존 교차 시험 세트 표 (같은지 확인)")
    parser.add_argument("--photos", default=str(REPO_ROOT / "data" / "ai_photos" / "ai_photos.csv"),
                        help="prepare_ai_photos.py --normalize로 만든 사진 표 (맞춘 사진이 없는 검증 사진 찾기)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cross_path = Path(args.cross)
    revision = json.loads(cross_path.with_suffix(".meta.json").read_text(encoding="utf-8"))["revision"]
    exclude = excluded_rows(Path(args.photos))
    rows_by_split, _, revision = loader(revision)  # 교차 시험 세트와 같은 데이터 버전
    table, stats = build_unified(rows_by_split, seed=args.seed, val_exclude_rows=exclude)
    verify_unified(table, rows_by_split, cross_reference=read_cross(cross_path))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)
    group = lambda split: "validation" if split == VAL_SPLIT else "test"  # noqa: E731
    counts = {g: dict(sorted(Counter(r["type"] for r in table if group(r["split"]) == g).items()))
              for g in ("test", "validation")}
    meta = {
        "dataset": mm.DATASET, "revision": revision,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed, "dup_thr": DUP_THR, "topk": TOPK,
        "types": {"TT": "진짜 사진 + 그 사건의 기사 글 (True)",
                  "TT_x": "진짜 사진 + 다른 사건의 기사 글, 내용이 비슷한 글로 고름 (False, 맥락 불일치)",
                  "TF": "진짜 사진 + 그 사건의 지어낸 글 (False)",
                  "FT": "AI 사진 + 그 사건의 기사 글 (False)",
                  "FF": "AI 사진 + 그 사건의 지어낸 글 (False)"},
        "label": {"is_ai": "0 = 진짜 사진, 1 = AI 사진",
                  "text_fake": "0 = 기사 글(사실), 1 = GPT-4가 지어낸 글(거짓)",
                  "is_mismatch": "0 = 같은 사건의 글, 1 = 다른 사건의 글",
                  "label": "TRUE = 세 가지가 모두 맞음, FALSE = 하나라도 틀림"},
        "note": "시험 세트의 TT·TF·FT·FF는 cross_test_pairs.csv와 문항 번호까지 같다.",
        "counts": counts, "total_rows": len(table),
        "validation_excluded_rows": sorted(exclude), "stats": stats,
    }
    meta_path = Path(args.out).with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MiRAGeNews revision: {revision}")
    for split, s in stats.items():
        print(f"{split:16s} 사건 {s['events']}개 → {5 * s['events']}문항 (뺀 사건 {s['excluded_events']}개, "
              f"맥락 불일치 글 유사도 평균 {s['context_mean_sim']:.3f} / 아무 글 {s['random_mean_sim']:.3f})")
    print(f"검증 통과. 저장: {args.out} ({len(table)}문항), {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
