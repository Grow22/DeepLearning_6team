#!/usr/bin/env python3
"""최종 구성(기준값 원칙)을 저장된 점수 파일만으로 다시 채점한다 (CLIP 특징 파일이 없는 컴퓨터용).

- M1·M3 기준값: thresholds_claude_full.json (choose_thresholds.py가 val에서 정한 값, 목표 2% · 상대 점수)
- M3 점수: context/scores_snorm_test.csv, M1 점수: commfor/preds_commfor384_tval_norm.csv
- M2: Claude(0.5) 또는 Guardian RAG + Qwen3-8B (기준값 0.5 / val 글 291개에서 정한 0.9976·0.9998)
choose_thresholds.py와 같은 규칙(하나라도 걸리면 FALSE). Claude 결과(16.2% / 81.7%)가 그대로 나오는지 먼저 확인한다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/pipeline/score_final_saved.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pipeline as P  # noqa: E402


def main() -> int:
    th = json.loads((HERE / "thresholds_claude_full.json").read_text())["0.02_snorm"]
    m1 = {r["image_id"]: float(r["score"]) for r in P.read_csv(P.YUMIN / "commfor" / "preds_commfor384_tval_norm.csv")}
    m3 = {r["item_id"]: float(r["snorm"]) for r in P.read_csv(P.YUMIN / "context" / "scores_snorm_test.csv")}
    items_all = P.read_csv(P.REPO_ROOT / "data" / "ai_photos" / "unified_test.csv")

    def pct(x):
        return f"{x * 100:.1f}%"
    lines = ["# 최종 구성 (기준값 원칙) — M2별 비교, 통일 평가 세트 test", "",
             f"- M1 기준값 {th['m1']:.4f}, M3 상대 점수 기준값 {th['m3']:.4f} (val 진짜 쪽 오판 2%, `thresholds_claude_full.json`)",
             "- RAG 기준값 0.9976 / 0.9998 = val 글 291개 중 사실 글 오판 10% / 5%",
             "- RAG는 test 글 1,660개 중 1,650개만 결과가 있어요 (Guardian 하루 한도). 결과가 없는 문항은 빼고 채점", "",
             "| M2 | 문항 | Accuracy | False Precision | False Recall | False F1 | 균형 정확도 | 진짜 뉴스 오판 | 종류별 TT / TT_x / TF / FT / FF |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, kind, t2 in [("Claude + 웹 검색", "claude", 0.5), ("RAG Qwen3-8B, 0.5", "rag", 0.5),
                           ("RAG Qwen3-8B, val 10% (0.9976)", "rag", 0.9976),
                           ("RAG Qwen3-8B, val 5% (0.9998)", "rag", 0.9998)]:
        m2 = P.module2(kind, t2)
        items, pred = [], []
        for r in items_all:
            b = P.text_pred(m2, kind, r["text"])
            if b is None:
                continue
            a = m1[P.image_id(r["image_path"])] >= th["m1"]
            c = m3[r["item_id"]] >= th["m3"]
            items.append(r)
            pred.append(int(bool(a or b or c)))
        m = P.metrics(items, pred)
        lines.append(f"| {name} | {m['n']:,} | {pct(m['acc'])} | {pct(m['prec'])} | {pct(m['rec'])} | {pct(m['f1'])} | "
                     f"{pct(m['bal'])} | {pct(m['tt_false_alarm'])} | "
                     + " / ".join(pct(m['by_type'][t]) for t in P.TYPES) + " |")
    out = "\n".join(lines) + "\n"
    (HERE / "metrics_final_by_m2.md").write_text(out, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
