#!/usr/bin/env python3
"""기준값 원칙 "진짜 뉴스 오판을 최소로"를 val에서 적용하고, test 공통 아키텍처를 다시 채점한다.

원칙 (미리 정함): 모듈마다 val의 "진짜 쪽"이 잘못 걸리는 비율이 목표(기본 5%) 이하가 되는 가장 낮은 기준값을 쓴다.
- M1 사진: MiRAGeNews validation의 진짜 사진 (형식 맞춘 사진) → AI로 잘못 보는 비율 ≤ 목표
           (점수: score_val_cpu.py가 만든 scores_commfor384_validation.csv)
- M3 맥락: unified_val의 TT → "다른 사건"으로 잘못 보는 비율 ≤ 목표 (절대 점수 / 상대 점수)
- M2 글  : val 결과가 없어서 기존 기준(거짓 확률 0.5)을 그대로 쓴다. RAG val을 돌리면 같은 원칙으로 바꾼다.
기준값은 val에서만 정하고 test에는 그대로 쓴다. 목표 여러 개(2%, 5%, 10%)의 결과를 같이 보여준다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/pipeline/choose_thresholds.py --text claude
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "context"))
import run_pipeline as P  # noqa: E402
import context_compare as C  # noqa: E402


def cap(real_scores: np.ndarray, target: float) -> float:
    """진짜 쪽 점수의 (1 - target) 분위수: 이 값 이상이면 '문제 있음'."""
    return float(np.quantile(real_scores, 1 - target))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="claude", choices=["claude", "rag"])
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--targets", default="0.02,0.05,0.10")
    args = p.parse_args()
    targets = [float(t) for t in args.targets.split(",")]

    # ---- val 점수 ----
    m1v = P.read_csv(P.YUMIN / "commfor" / "scores_commfor384_validation.csv")
    m1_real = np.array([float(r["score_norm"]) for r in m1v if r["label"] == "0"])
    m1_ai = np.array([float(r["score_norm"]) for r in m1v if r["label"] == "1"])
    val, test = C.load("unified_val"), C.load("unified_test")
    sv = C.scores(*val, val[1], val[2], same_bank=True)
    st = C.scores(*test, val[1], val[2], same_bank=False)
    vtypes = np.array([r["type"] for r in val[0]])

    # ---- test 문항 ----
    items = P.read_csv(P.REPO_ROOT / "data" / "ai_photos" / "unified_test.csv")
    m1_score = {r["image_id"]: float(r["score"]) for r in P.read_csv(P.YUMIN / "commfor" / "preds_commfor384_tval_norm.csv")}
    m2 = P.module2(args.text)
    t_index = {r["item_id"]: i for i, r in enumerate(test[0])}
    if args.subset:
        keep = {r["item_id"] for r in P.read_csv(P.YUMIN / "text_check" / f"subset_items_{args.subset}.csv")}
        items = [r for r in items if r["item_id"] in keep]
    items = [r for r in items if P.text_pred(m2, args.text, r["text"]) is not None]

    def run(t1: float, m3kind: str, t3: float):
        pred = []
        for r in items:
            a = m1_score[P.image_id(r["image_path"])] >= t1
            b = P.text_pred(m2, args.text, r["text"])
            c = st[m3kind][t_index[r["item_id"]]] >= t3
            pred.append(int(bool(a or b or c)))
        return P.metrics(items, pred)

    def pct(x):
        return f"{x * 100:.1f}%"
    old_t1 = json.loads((P.YUMIN / "commfor" / "thresholds_commfor384.json").read_text())["tval"]
    lines = ["# 기준값 원칙: 진짜 뉴스 오판을 최소로 (val에서 정함)", "",
             f"- 문항 {len(items):,}개 · M2 = {args.text} (기준 0.5 그대로)",
             f"- M1 val: 진짜 {len(m1_real):,}장 · AI {len(m1_ai):,}장 (형식 맞춘 사진). 기존 M1 기준값 {old_t1:.4f}은 정확도 최대로 정한 값",
             "- 목표 = 모듈마다 val의 진짜 쪽이 잘못 걸리는 비율의 상한", "",
             "| 목표 | M1 기준값 | val에서 AI 사진 잡음 | M3 점수 | 진짜 뉴스 오판 (test) | 균형 정확도 | False F1 | 종류별 정확도 TT / TT_x / TF / FT / FF |",
             "|---|---|---|---|---|---|---|---|"]
    base = run(old_t1, "raw", C.one_line((vtypes[np.isin(vtypes, ['TT', 'TT_x'])] == 'TT_x').astype(int),
                                          sv["raw"][np.isin(vtypes, ["TT", "TT_x"])]))
    lines.append(f"| 기존 (정확도·균형 최대) | {old_t1:.4f} | {(m1_ai >= old_t1).mean() * 100:.1f}% | 절대 | "
                 f"{pct(base['tt_false_alarm'])} | {pct(base['bal'])} | {pct(base['f1'])} | "
                 + " / ".join(pct(base['by_type'][t]) for t in P.TYPES) + " |")
    chosen = {}
    for tg in targets:
        t1 = cap(m1_real, tg)
        for kind in ("raw", "snorm"):
            t3 = cap(sv[kind][vtypes == "TT"], tg)
            m = run(t1, kind, t3)
            chosen[f"{tg}_{kind}"] = {"m1": t1, "m3": t3}
            lines.append(f"| {tg * 100:.0f}% | {t1:.4f} | {(m1_ai >= t1).mean() * 100:.1f}% | "
                         f"{'상대' if kind == 'snorm' else '절대'} | {pct(m['tt_false_alarm'])} | {pct(m['bal'])} | "
                         f"{pct(m['f1'])} | " + " / ".join(pct(m['by_type'][t]) for t in P.TYPES) + " |")
    tag = f"{args.text}{'_sub' + str(args.subset) if args.subset else '_full'}"
    out = "\n".join(lines) + "\n"
    (HERE / f"metrics_thresholds_{tag}.md").write_text(out, encoding="utf-8")
    (HERE / f"thresholds_{tag}.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
