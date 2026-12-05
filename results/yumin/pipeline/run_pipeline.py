#!/usr/bin/env python3
"""공통 아키텍처(실험계획 PDF)대로 세 모듈을 이어 붙여 통일 평가 세트를 채점한다.

    Module 1 사진 진위 ─┐
                        ├─ 둘 다 진짜/사실? ─ 예 → Module 3 맥락 ─ 맞음 → TRUE
    Module 2 글 사실   ─┘          └ 아니오 → FALSE              └ 안 맞음 → FALSE

모듈 점수는 이미 만든 파일을 읽기만 한다 (모델을 다시 돌리지 않는다). 기준값은 각 파일을 만들 때 val에서 정한 것을 그대로 쓴다.
- Module 1: Community Forensics 384, 형식 맞춘 사진, 기준값 = MiRAGeNews validation   (results/yumin/commfor/preds_commfor384_tval_norm.csv)
- Module 2: 둘 중 하나
    rag     : Guardian + Qwen3-8B (CPU, 부분 세트)                                      (results/yumin/text_check/raw_qwen3-8b_guardian_unifiedsub.jsonl)
    claude  : 장성준 님 Claude Haiku 5.5 + 웹 검색 (test 글 전체)                         (results/장성준/factcheck_scores.csv)
- Module 3: CLIP 유사도, 기준값 = unified_val                                          (results/yumin/context/scores_clip_context.csv)

지표 (PDF): Accuracy, False Precision, False Recall, False F1  (FALSE = 허위 정보를 양성으로 본다)
추가: 균형 정확도, 진짜 뉴스(TT)를 FALSE로 잘못 판정한 비율, 종류별 정확도, "전부 FALSE" 비교 줄
절제 실험: 모듈을 하나씩 / 둘씩 / 셋 다 쓴 경우를 같은 문항에서 비교한다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/pipeline/run_pipeline.py --text claude            # test 6,250문항 전체
    python results/yumin/pipeline/run_pipeline.py --text rag --subset 60   # RAG 부분 세트 300문항
    python results/yumin/pipeline/run_pipeline.py --text claude --subset 60  # 같은 300문항에서 비교
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
YUMIN = REPO_ROOT / "results" / "yumin"
TYPES = ["TT", "TT_x", "TF", "FT", "FF"]


def norm(t: str) -> str:
    return " ".join(t.split())


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def image_id(path: str) -> str:
    """images/<split>/<행>.<확장자> → <split>-<행 5자리>"""
    parts = Path(path).parts
    return f"{parts[-2]}-{int(Path(path).stem):05d}"


# ---------------------------------------------------------------------------
# 모듈 판정 읽기: 문항 → 1 (문제 있음: AI / 거짓 / 안 맞음), 0 (문제 없음), None (판정 없음)
# ---------------------------------------------------------------------------
def module1() -> dict[str, int]:
    return {r["image_id"]: int(r["pred"]) for r in read_csv(YUMIN / "commfor" / "preds_commfor384_tval_norm.csv")}


def module2(kind: str, th: float = 0.5) -> dict[str, int]:
    """글 → 1 거짓 / 0 사실 (키는 띄어쓰기를 정리한 글). RAG는 부분 세트(277) + test 전체 결과를 합쳐 읽는다."""
    if kind == "claude":
        rows = read_csv(REPO_ROOT / "results" / "장성준" / "factcheck_scores.csv")
        by_id = {r["text_id"]: int(float(r["p_false"]) >= 0.5) for r in rows}
        return {"__by_id__": by_id}  # type: ignore[dict-item]
    out = {}
    for name in ("raw_qwen3-8b_guardian_unifiedsub.jsonl", "raw_qwen3-8b_guardian_v1_testfullsub.jsonl"):
        path = YUMIN / "text_check" / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            s = d.get("score")
            if s is None or (isinstance(s, float) and math.isnan(s)):
                out[norm(d["text"])] = int(str(d.get("verdict", "")).lower() == "fake")
            else:
                out[norm(d["text"])] = int(s >= th)
    return out


def text_pred(m2: dict, kind: str, text: str):
    if kind == "claude":
        return m2["__by_id__"].get(hashlib.sha1(norm(text).encode("utf-8")).hexdigest()[:12])
    return m2.get(norm(text))


def module3(kind: str = "raw") -> dict[str, int]:
    """raw: CLIP 유사도 그대로 / snorm: 상대 점수 (context_compare.py). 기준값은 둘 다 unified_val에서 정함."""
    if kind == "snorm":
        return {r["item_id"]: int(r["pred_mismatch"]) for r in read_csv(YUMIN / "context" / "scores_snorm_test.csv")}
    return {r["item_id"]: int(r["pred_mismatch"]) for r in read_csv(YUMIN / "context" / "scores_clip_context.csv")
            if r["set"] == "unified_test"}


# ---------------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------------
def metrics(items: list[dict], pred_false: list[int]) -> dict:
    y = [int(r["label"] == "FALSE") for r in items]
    tp = sum(1 for a, b in zip(y, pred_false) if a and b)
    fp = sum(1 for a, b in zip(y, pred_false) if not a and b)
    fn = sum(1 for a, b in zip(y, pred_false) if a and not b)
    tn = sum(1 for a, b in zip(y, pred_false) if not a and not b)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    by_type = {}
    for t in TYPES:
        idx = [i for i, r in enumerate(items) if r["type"] == t]
        by_type[t] = sum(int(pred_false[i] == y[i]) for i in idx) / len(idx) if idx else float("nan")
    return {"n": len(items), "acc": (tp + tn) / len(items), "prec": prec, "rec": rec, "f1": f1,
            "bal": ((tn / (tn + fp) if tn + fp else 0) + rec) / 2,
            "tt_false_alarm": fp / (tn + fp) if tn + fp else float("nan"), "by_type": by_type}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="claude", choices=["claude", "rag"])
    p.add_argument("--subset", type=int, default=None, help="text_check/subset_items_<N>.csv의 문항만 쓴다")
    p.add_argument("--m3", default="raw", choices=["raw", "snorm"], help="맥락 점수: 절대(raw) / 상대(snorm)")
    p.add_argument("--m2-th", type=float, default=0.5, help="RAG 거짓 확률 기준값 (val에서 정한 값만 쓴다)")
    args = p.parse_args()

    items = read_csv(REPO_ROOT / "data" / "ai_photos" / "unified_test.csv")
    if args.subset:
        keep = {r["item_id"] for r in read_csv(YUMIN / "text_check" / f"subset_items_{args.subset}.csv")}
        items = [r for r in items if r["item_id"] in keep]
    m1, m2, m3 = module1(), module2(args.text, args.m2_th), module3(args.m3)

    rows, missing = [], {"m1": 0, "m2": 0, "m3": 0}
    for r in items:
        a = m1.get(image_id(r["image_path"]))
        b = text_pred(m2, args.text, r["text"])
        c = m3.get(r["item_id"])
        for k, v in (("m1", a), ("m2", b), ("m3", c)):
            missing[k] += v is None
        if None in (a, b, c):
            continue
        rows.append({**r, "m1_ai": a, "m2_fake": b, "m3_mismatch": c})
    print(f"문항 {len(items)}개 중 세 모듈 판정이 다 있는 {len(rows)}개로 채점 (빠짐: {missing})")

    # 절제 실험: 어떤 모듈을 켤지. 꺼진 모듈은 "문제 없음"으로 본다.
    configs = [("전부 FALSE로 찍기", None),
               ("M1 사진만", (1, 0, 0)), ("M2 글만", (0, 1, 0)), ("M3 맥락만", (0, 0, 1)),
               ("M1 + M2", (1, 1, 0)), ("M1 + M2 + M3 (공통 아키텍처)", (1, 1, 1))]
    results = []
    for name, on in configs:
        if on is None:
            pred = [1] * len(rows)
        else:
            pred = []
            for r in rows:
                bad12 = (on[0] and r["m1_ai"]) or (on[1] and r["m2_fake"])
                # M3는 사진·글이 둘 다 통과했을 때만 본다 (PDF 흐름)
                bad3 = on[2] and not bad12 and r["m3_mismatch"]
                pred.append(int(bool(bad12 or bad3)))
        results.append((name, metrics(rows, pred)))

    def pct(x):
        return "-" if x != x else f"{x * 100:.1f}%"
    m2_name = {"claude": "장성준 님 Claude Haiku 5.5 + 웹 검색", "rag": "Guardian RAG + Qwen3-8B"}[args.text]
    title = f"통일 평가 세트 test{' 부분 세트 (종류마다 ' + str(args.subset) + ')' if args.subset else ''}"
    lines = [f"# 공통 아키텍처 채점: {title}", "",
             f"- 문항 {len(rows):,}개 (TRUE {sum(r['label'] == 'TRUE' for r in rows):,} / FALSE {sum(r['label'] == 'FALSE' for r in rows):,})",
             "- M1 사진: Community Forensics 384 (형식 맞춘 사진, 기준값 MiRAGeNews validation)",
             f"- M2 글: {m2_name} (거짓 확률 {args.m2_th:g} 기준{'' if args.m2_th == 0.5 else ', unified_val 글 291개에서 정함'})",
             f"- M3 맥락: CLIP ViT-L/14 {'상대 점수(S-norm)' if args.m3 == 'snorm' else '유사도'} (기준값 unified_val), 사진·글이 둘 다 통과한 문항에만 적용",
             "- FALSE(허위 정보)를 양성으로 본 지표예요. 진짜 뉴스 오판 = TT를 FALSE로 판정한 비율", "",
             "| 구성 | Accuracy | False Precision | False Recall | False F1 | 균형 정확도 | 진짜 뉴스 오판 |",
             "|---|---|---|---|---|---|---|"]
    for name, m in results:
        lines.append(f"| {name} | {pct(m['acc'])} | {pct(m['prec'])} | {pct(m['rec'])} | {pct(m['f1'])} | "
                     f"{pct(m['bal'])} | {pct(m['tt_false_alarm'])} |")
    lines += ["", "**종류별 정확도**", "", "| 구성 | " + " | ".join(TYPES) + " |", "|---|" + "---|" * len(TYPES)]
    for name, m in results:
        lines.append(f"| {name} | " + " | ".join(pct(m["by_type"][t]) for t in TYPES) + " |")
    out = "\n".join(lines) + "\n"
    tag = f"{args.text}{'_sub' + str(args.subset) if args.subset else '_full'}{'_snorm' if args.m3 == 'snorm' else ''}{'' if args.m2_th == 0.5 else f'_th{args.m2_th:g}'}"
    (HERE / f"metrics_pipeline_{tag}.md").write_text(out, encoding="utf-8")
    with open(HERE / f"preds_pipeline_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "type", "label", "m1_ai", "m2_fake", "m3_mismatch", "final"])
        for r in rows:
            bad = r["m1_ai"] or r["m2_fake"] or r["m3_mismatch"]
            w.writerow([r["item_id"], r["type"], r["label"], r["m1_ai"], r["m2_fake"], r["m3_mismatch"],
                        "FALSE" if bad else "TRUE"])
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
