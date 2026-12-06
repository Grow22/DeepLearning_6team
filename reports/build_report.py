#!/usr/bin/env python3
"""장성준 실험 보고서 만들기: 통합 Test 5,000문항 예측 → 지표 표 → 그림 → README.

팀원 Qwen 실험(qwen-mirage-experiment 브랜치)과 같은 기준으로 평가한다.
    - 통합 Test 5,000문항: 글 TRUE/FALSE × 사진 REAL/FAKE, 조합마다 1,250문항 (데이터 준비의 교차 시험 세트)
    - 최종 정답: 글이 TRUE이고 사진이 REAL일 때만 TRUE (AND 규칙)
    - Positive: 글·최종은 FALSE, 사진은 FAKE
    - 사진은 정규화 사진(가운데 256×256 + 같은 품질 JPEG)으로 판정
판정기:
    - 사진: UnivFD 방식 (results/장성준/univfd_normalized.py, 기준값은 validation에서 고름)
    - 글: Claude Haiku 5.5 + 웹 검색 (results/장성준/factcheck.py, 거짓일 확률 0.5 이상이면 FALSE)

실행 (저장소 맨 위 폴더에서, univfd_normalized.py를 먼저 실행한 뒤):
    python reports/build_report.py --qwen data/qwen/final_predictions.csv   # README는 팀원 Qwen 비교가 있어야 채워진다
결과:
    reports/data/*.csv              문항별 예측, 지표, 조합별·분할별 표 (글·사진 원문은 넣지 않음)
    reports/figures/split_accuracy.png  분할별 정확도 그림
    README.md                       보고서 (reports/README_template.md의 <<이름>> 자리에 숫자·표를 채운다)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
sys.path.insert(0, str(REPO_ROOT / "results" / "장성준"))
from factcheck import text_id  # noqa: E402

TEST_SPLITS = ["test1_nyt_mj", "test2_bbc_dalle", "test3_cnn_dalle", "test4_bbc_sdxl", "test5_cnn_sdxl"]
SPLIT_NAMES = {"test1_nyt_mj": "NYT / Midjourney", "test2_bbc_dalle": "BBC / DALL-E 3", "test3_cnn_dalle": "CNN / DALL-E 3",
               "test4_bbc_sdxl": "BBC / SDXL", "test5_cnn_sdxl": "CNN / SDXL"}
CASES = [("TRUE", "REAL"), ("TRUE", "FAKE"), ("FALSE", "REAL"), ("FALSE", "FAKE")]
METRIC_FIELDS = ["Model", "Samples", "Correct", "Incorrect", "Accuracy", "Precision", "Recall", "F1", "Macro F1",
                 "Balanced Accuracy", "Specificity", "FPR", "FNR", "TP", "TN", "FP", "FN"]
ITEM_FIELDS = ["item_id", "split", "text_id", "image_id", "text_truth", "image_truth", "final_truth", "text_verdict", "text_p_false",
               "text_prediction", "image_score", "image_prediction", "final_prediction"]
QWEN_MODELS = {"A": "A_Baseline", "B": "B_Image_RAG_GenD", "C": "C_Text_RAG", "D": "D_Full_Hybrid", "E": "E_Selective_Hybrid"}
TEXT_THRESHOLD = 0.5
# 그림 색 (dataviz 기본 범주 순서: 파랑, 주황, 청록 …)
COLORS = ["#257de0", "#f47230", "#00b894", "#7b61ff", "#e0457b"]
INK2, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"
KOREAN_FONTS = ["Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "NanumGothic"]


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def binary_metrics(truth, pred) -> dict:
    """truth·pred: 1이면 Positive(허위·AI). 분모가 0이면 0으로 친다 (팀원 보고서와 같은 정의)."""
    t, p = np.asarray(truth, dtype=bool), np.asarray(pred, dtype=bool)
    tp, tn, fp, fn = int((t & p).sum()), int((~t & ~p).sum()), int((~t & p).sum()), int((t & ~p).sum())

    def div(a, b):
        return a / b if b else 0.0

    n, recall, specificity = len(t), div(tp, tp + fn), div(tn, tn + fp)
    f1, f1_neg = div(2 * tp, 2 * tp + fp + fn), div(2 * tn, 2 * tn + fn + fp)
    return {"Samples": n, "Correct": tp + tn, "Incorrect": fp + fn, "Accuracy": div(tp + tn, n),
            "Precision": div(tp, tp + fp), "Recall": recall, "F1": f1, "Macro F1": (f1 + f1_neg) / 2,
            "Balanced Accuracy": (recall + specificity) / 2, "Specificity": specificity, "FPR": div(fp, fp + tn),
            "FNR": div(fn, fn + tp), "TP": tp, "TN": tn, "FP": fp, "FN": fn}


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_image_scores(path: Path) -> dict:
    """사진 점수 파일 → {image_id: AI일 확률}. univfd.py의 scores.csv(input,id,…)면 원본 사진 줄만 쓴다."""
    rows = read_csv(path)
    if rows and "image_id" in rows[0]:
        return {r["image_id"]: float(r["score"]) for r in rows}
    return {r["id"]: float(r["score"]) for r in rows if r.get("input") == "original"}


def load_items(data: Path, factcheck_csv: Path, image_scores_csv: Path, image_threshold: float) -> list[dict]:
    """통합 Test 문항마다 정답과 예측. 글은 거짓일 확률 0.5 이상이면 FALSE, 사진은 기준값 이상이면 FAKE."""
    photo_id = {r["image_path"]: r["image_id"] for r in read_csv(data / "ai_photos" / "ai_photos.csv")}
    fact = {r["text_id"]: r for r in read_csv(factcheck_csv)}
    image = read_image_scores(image_scores_csv)
    items = []
    for r in read_csv(data / "ai_photos" / "cross_test.csv"):
        tid, iid = text_id(r["text"]), photo_id.get(r["image_path"])
        if tid not in fact:
            raise SystemExit(f"{r['item_id']}의 글 판정 결과가 없어요. python results/장성준/factcheck.py 를 먼저 실행해 주세요.")
        if iid not in image:
            raise SystemExit(f"{r['item_id']}의 사진 판정 결과가 없어요. python results/장성준/univfd_normalized.py 를 먼저 실행해 주세요.")
        p_false, score = float(fact[tid]["p_false"]), image[iid]
        text_truth = "FALSE" if r["text_fake"] == "1" else "TRUE"
        image_truth = "FAKE" if r["is_ai"] == "1" else "REAL"
        text_pred = "FALSE" if p_false >= TEXT_THRESHOLD else "TRUE"
        image_pred = "FAKE" if score >= image_threshold else "REAL"
        items.append({"item_id": r["item_id"], "split": r["split"], "text_id": tid, "image_id": iid,
                      "text_truth": text_truth, "image_truth": image_truth,
                      "final_truth": "FALSE" if text_truth == "FALSE" or image_truth == "FAKE" else "TRUE",
                      "text_verdict": fact[tid]["verdict"], "text_p_false": p_false, "text_prediction": text_pred,
                      "image_score": score, "image_prediction": image_pred,
                      "final_prediction": "FALSE" if text_pred == "FALSE" or image_pred == "FAKE" else "TRUE"})
    return items


def metrics_of(items, target: str, pred_key: str | None = None) -> dict:
    """target: text / image / final. Positive는 FALSE(글·최종) 또는 FAKE(사진)."""
    pos = "FAKE" if target == "image" else "FALSE"
    key = pred_key or f"{target}_prediction"
    return binary_metrics([r[f"{target}_truth"] == pos for r in items], [r[key] == pos for r in items])


def render(template: str, values: dict) -> str:
    """<<이름>> 자리를 values로 채운다. 없는 이름이 있으면 KeyError."""
    return re.sub(r"<<([a-z0-9_]+)>>", lambda m: str(values[m.group(1)]), template)


# ---------------------------------------------------------------------------
# 표 (마크다운)
# ---------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def num(x: int) -> str:
    return f"{x:,}"


def md_table(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "|".join(["---"] + ["---:"] * (len(header) - 1))
    lines = ["| " + " | ".join(header) + " |", "|" + align + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# (머리글, 지표 이름). 허위 = 텍스트 FALSE·이미지 FAKE (Positive)
FINAL_COLS = [("Accuracy", "Accuracy"), ("Balanced Acc.", "Balanced Accuracy"), ("Macro F1", "Macro F1"),
              ("Recall (허위 탐지율)", "Recall"), ("FPR (정상 오탐률)", "FPR")]
DETECTOR_COLS = [("Accuracy", "Accuracy"), ("Recall (허위 탐지율)", "Recall"), ("FPR (정상 오탐률)", "FPR")]
QWEN_TEXT = [("Qwen", "Qwen"), ("Text RAG", "Text RAG"), ("Selective Text RAG", "Selective")]
QWEN_IMAGE = [("Qwen", "Qwen"), ("Image RAG + GenD", "Hybrid")]


def metric_table(first: str, cols: list[tuple[str, str]], rows: list[tuple[str, dict]]) -> str:
    return md_table([first, *(h for h, _ in cols)], [[name, *(pct(m[k]) for _, k in cols)] for name, m in rows])


def final_table(ours: dict, qwen: dict | None) -> str:
    """최종 판별: 우리 → 팀원 Qwen A–E → Always FALSE 기준선."""
    rows = [("**우리: UnivFD + Claude**", ours["final"])]
    if qwen:
        rows += [(f"Qwen {k}", qwen["final"][k]) for k in QWEN_MODELS]
    return metric_table("모델", FINAL_COLS, rows + [("Always FALSE", ours["always_false"])])


def detector_table(ours: dict, qwen: dict | None) -> str:
    """판별기별: 텍스트(우리 → 팀원), 이미지(우리 → 팀원)."""
    rows = [("**텍스트: Claude Haiku + 웹 검색 (우리)**", ours["text"])]
    if qwen:
        rows += [(f"텍스트: {name} (팀원)", qwen["text"][key]) for name, key in QWEN_TEXT]
    rows.append(("**이미지: UnivFD (우리)**", ours["image"]))
    if qwen:
        rows += [(f"이미지: {name} (팀원)", qwen["image"][key]) for name, key in QWEN_IMAGE]
    return metric_table("판별기", DETECTOR_COLS, rows)


# ---------------------------------------------------------------------------
# 통일 평가 세트 (Exp 1–6, results/장성준/unified_eval.py의 문항별 판정)
# ---------------------------------------------------------------------------
UNIFIED_TYPES = ["TT", "TT_x", "TF", "FT", "FF"]
UNIFIED_TYPE_NAMES = {"TT": "TT 정상", "TT_x": "TT_x 맥락 불일치", "TF": "TF 거짓 글", "FT": "FT AI 사진", "FF": "FF 둘 다 가짜"}
UNIFIED_EXPS = {"exp1": ("Exp 1", "사진 UnivFD + 글 Claude(웹 검색), 맥락 모듈 없음"),
                "exp2": ("Exp 2", "Exp 1 + 맥락 CLIP"),
                "exp3": ("Exp 3", "Exp 2에서 웹 검색만 뺌"),
                "exp4": ("Exp 4", "Exp 2에서 사진 판별만 CommFor로 바꿈"),
                "exp5": ("**Exp 5**", "Exp 4에서 1단계 조각만 무늬가 가장 많은 곳으로 바꿈 (최종)"),
                "exp6": ("Exp 6", "Exp 5에서 1단계 조각만 1개 → 무늬가 많은 5개의 평균으로 바꿈")}
# (머리글, 지표 이름). 실험 계획 PDF의 지표(Accuracy, False Precision·Recall·F1) + 불균형을 보는 지표 2개
UNIFIED_COLS = [("Accuracy", "Accuracy"), ("False Precision", "Precision"), ("False Recall", "Recall"), ("False F1", "F1"),
                ("Balanced Acc.", "Balanced Accuracy"), ("1번 실수 (FPR)", "FPR")]


def read_baseline(path: Path, col: str, ids: set) -> dict:
    """팀 공통 Baseline(Qwen) 예측 → {item_id: TRUE/FALSE}. 통일 시험 세트와 문항이 똑같아야 한다."""
    rows = read_csv(path)
    got = {r["item_id"]: str(r.get(col, "")).strip().upper() for r in rows}
    if set(got) != ids:
        raise SystemExit(f"Baseline 파일의 문항이 통일 시험 세트와 달라요 ({len(got):,}개 vs {len(ids):,}개).")
    bad = sorted({v for v in got.values() if v not in ("TRUE", "FALSE")})
    if bad:
        raise SystemExit(f"Baseline 파일의 {col} 값은 TRUE/FALSE여야 해요 (예: {bad[0]!r}).")
    return got


def unified_summary(rows: list[dict], baseline: dict | None = None) -> dict:
    """실험(+Baseline, Always FALSE)마다 지표와 종류별 정확도. Positive = FALSE."""
    preds = {e: [r[e] for r in rows] for e in UNIFIED_EXPS}
    if baseline:
        preds["baseline"] = [baseline[r["item_id"]] for r in rows]
    preds["always_false"] = ["FALSE"] * len(rows)
    truth = [r["label"] == "FALSE" for r in rows]
    metrics = {k: binary_metrics(truth, [p == "FALSE" for p in v]) for k, v in preds.items()}
    types = {}
    for k, v in preds.items():
        types[k] = {}
        for t in UNIFIED_TYPES:
            sel = [p == r["label"] for p, r in zip(v, rows) if r["type"] == t]
            types[k][t] = sum(sel) / len(sel) if sel else 0.0
    return {"metrics": metrics, "types": types}


def unified_table(summary: dict) -> str:
    """Exp 1–6 → (Qwen Baseline) → Always FALSE. Baseline이 있으면 False F1 차이 칸을 붙인다."""
    m = summary["metrics"]
    has_base = "baseline" in m
    header = ["실험", "구성", *(h for h, _ in UNIFIED_COLS)] + (["Baseline 대비 (False F1)"] if has_base else [])
    names = [(k, *UNIFIED_EXPS[k]) for k in UNIFIED_EXPS]
    if has_base:
        names.append(("baseline", "Qwen Baseline", "Qwen3-VL-2B에 사진과 글을 함께 넣어 판정 (팀 공통)"))
    names.append(("always_false", "Always FALSE", "모든 문항을 FALSE로 (기준선)"))
    rows = []
    for key, name, desc in names:
        row = [name, desc, *(pct(m[key][k]) for _, k in UNIFIED_COLS)]
        if has_base:
            row.append("기준" if key == "baseline" else f"{(m[key]['F1'] - m['baseline']['F1']) * 100:+.2f}%p")
        rows.append(row)
    return md_table(header, rows, "|".join(["---", "---"] + ["---:"] * (len(header) - 2)))


def context_split_stats(rows: list[dict], threshold: float) -> dict:
    """분할마다 정상 짝(TT) 중 맥락 유사도가 기준값보다 낮은(안 맞는다고 볼) 비율."""
    out = {}
    for s in sorted({r["split"] for r in rows if r["type"] == "TT"}):
        sel = [float(r["cosine"]) < threshold for r in rows if r["type"] == "TT" and r["split"] == s]
        out[s] = sum(sel) / len(sel)
    return out


def claims_unified(summary: dict, split: dict) -> list[tuple[str, bool]]:
    """README '핵심 결과'의 통일 평가 세트 문장이 말하는 방향이 실제 결과와 맞는지 확인한다."""
    m, t = summary["metrics"], summary["types"]
    exps = ["exp1", "exp2", "exp3", "exp4"]  # Exp 4 문장은 Exp 1–4 안에서의 비교 (Exp 5는 Exp 4를 바꾼 실험)
    others = [v for s, v in split.items() if not s.startswith("test1")]
    return [
        ("통일 세트에서 Exp 2의 Accuracy·False F1이 Always FALSE보다 높다",
         m["exp2"]["Accuracy"] > m["always_false"]["Accuracy"] and m["exp2"]["F1"] > m["always_false"]["F1"]),
        ("맥락 모듈을 넣으면(Exp 1→2) TT_x 정확도는 오르고 TT 정확도는 내린다",
         t["exp2"]["TT_x"] > t["exp1"]["TT_x"] and t["exp2"]["TT"] < t["exp1"]["TT"]),
        ("BBC·CNN 정상 짝은 NYT보다 맥락 기준값 아래로 더 많이 떨어진다",
         bool(others) and split.get("test1_nyt_mj", 1.0) < min(others)),
        ("웹 검색을 빼면(Exp 3) 거짓 글 정확도와 Accuracy가 떨어진다",
         t["exp3"]["TF"] < t["exp2"]["TF"] and m["exp3"]["Accuracy"] < m["exp2"]["Accuracy"]),
        ("사진 판별만 CommFor로 바꾸면(Exp 2→4) FPR이 줄고, Exp 4의 Accuracy·Balanced Accuracy가 Exp 1–4 중 가장 높다",
         m["exp4"]["FPR"] < m["exp2"]["FPR"]
         and m["exp4"]["Accuracy"] == max(m[e]["Accuracy"] for e in exps)
         and m["exp4"]["Balanced Accuracy"] == max(m[e]["Balanced Accuracy"] for e in exps)),
        ("1단계 조각만 무늬가 가장 많은 곳으로 바꾸면(Exp 4→5) FPR이 줄고 False F1·Balanced Accuracy가 오르며, "
         "Exp 5의 Accuracy·False F1·Balanced Accuracy가 Exp 1–5 중 가장 높다",
         m["exp5"]["FPR"] < m["exp4"]["FPR"] and m["exp5"]["F1"] > m["exp4"]["F1"]
         and m["exp5"]["Balanced Accuracy"] > m["exp4"]["Balanced Accuracy"]
         and all(m["exp5"][k] == max(m[e][k] for e in [*exps, "exp5"]) for k in ("Accuracy", "F1", "Balanced Accuracy"))),
        ("1단계 조각을 무늬가 많은 5개의 평균으로 늘리면(Exp 5→6) False Recall은 오르지만 FPR이 늘고 "
         "Accuracy·False F1·Balanced Accuracy가 떨어진다",
         m["exp6"]["Recall"] > m["exp5"]["Recall"] and m["exp6"]["FPR"] > m["exp5"]["FPR"]
         and all(m["exp6"][k] < m["exp5"][k] for k in ("Accuracy", "F1", "Balanced Accuracy"))),
    ] + ([("최종 모델 Exp 5는 Qwen Baseline보다 Accuracy·False F1이 높고 1번 실수(FPR)가 낮다. "
           "Baseline은 2번 실수(FNR)가 Exp 5보다 적지만 False F1이 Always FALSE보다 낮다",
           m["exp5"]["Accuracy"] > m["baseline"]["Accuracy"] and m["exp5"]["F1"] > m["baseline"]["F1"]
           and m["exp5"]["FPR"] < m["baseline"]["FPR"] and m["baseline"]["FNR"] < m["exp5"]["FNR"]
           and m["baseline"]["F1"] < m["always_false"]["F1"])] if "baseline" in m else [])


def crop_count_summary(by_count: dict, rows: list[dict]) -> dict:
    """조각 수별 분석: 사진 단계(진짜·AI 사진을 AI로 본 비율)와, 같은 흐름(사진·글 → 맥락)으로 낸 최종 지표.

    by_count: commfor_multicrop.predictions_by_count 결과 {k: {threshold, preds, labels}} (시험 사진만).
    rows: 통일 평가 세트 문항 (image_id, label, text_search, context).
    """
    truth = [r["label"] == "FALSE" for r in rows]
    out = {}
    for k, d in sorted(by_count.items()):
        preds, labels = d["preds"], d["labels"]
        real = [preds[i] for i, lab in labels.items() if lab == 0]
        ai = [preds[i] for i, lab in labels.items() if lab == 1]
        final = [bool(preds[r["image_id"]]) or r["text_search"] == "FALSE" or r["context"] == "MISMATCH" for r in rows]
        out[k] = {"threshold": d["threshold"], "real_as_ai": sum(real) / len(real), "ai_as_ai": sum(ai) / len(ai),
                  **binary_metrics(truth, final)}
    return out


def crop_count_table(summary: dict) -> str:
    """조각 수(1 = Exp 5, 가장 큰 수 = Exp 6)마다 기준값·사진 단계·최종 지표."""
    last = max(summary)
    name = {1: "**1 (Exp 5)**", last: f"{last} (Exp 6)"}
    header = ["조각 수", "기준값", "사진: 진짜를 AI로", "사진: AI를 AI로", "False F1", "Accuracy", "Balanced Acc.",
              "1번 실수 (FPR)", "2번 실수 (FNR)"]
    rows = [[name.get(k, str(k)), f"{s['threshold']:.3g}", pct(s["real_as_ai"]), pct(s["ai_as_ai"]), pct(s["F1"]),
             pct(s["Accuracy"]), pct(s["Balanced Accuracy"]), pct(s["FPR"]), pct(s["FNR"])] for k, s in summary.items()]
    return md_table(header, rows)


def claims_crop_count(summary: dict, usum: dict) -> list[tuple[str, bool]]:
    """조각 수 표 문장 확인: 양 끝(1개·가장 많이)이 Exp 5·6과 같고, 조각을 늘릴수록 False F1이 내려간다."""
    m, ks = usum["metrics"], sorted(summary)
    same = all(abs(summary[k][key] - m[e][key]) < 1e-12
               for k, e in ((ks[0], "exp5"), (ks[-1], "exp6")) for key in ("Accuracy", "F1", "FPR", "FNR"))
    return [("조각 수 표의 1개·5개 줄은 Exp 5·Exp 6과 같다", same),
            ("조각을 늘릴수록(1→5) False F1이 계속 내려간다", all(summary[a]["F1"] > summary[b]["F1"] for a, b in zip(ks, ks[1:])))]


def mcnemar(rows: list[dict], a: str, b: str) -> tuple[int, int, float]:
    """두 실험의 문항별 정오 비교: (a만 맞힌 수, b만 맞힌 수, 정확한 양측 McNemar p값)."""
    from math import comb
    only_a = sum(r[a] == r["label"] and r[b] != r["label"] for r in rows)
    only_b = sum(r[b] == r["label"] and r[a] != r["label"] for r in rows)
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def unified_type_table(summary: dict) -> str:
    """종류별 정확도 (정답을 맞힌 비율)."""
    keys = list(UNIFIED_EXPS) + (["baseline"] if "baseline" in summary["types"] else [])
    names = {k: UNIFIED_EXPS[k][0] for k in UNIFIED_EXPS} | {"baseline": "Qwen Baseline"}
    return md_table(["실험", *(UNIFIED_TYPE_NAMES[t] for t in UNIFIED_TYPES)],
                    [[names[k], *(pct(summary["types"][k][t]) for t in UNIFIED_TYPES)] for k in keys])


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in KOREAN_FONTS if f in names), None)
    if family:
        plt.rcParams["font.family"] = family
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 10})
    return plt


def style_axis(ax, ymax=100):
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def grouped_bars(ax, categories: list[str], series: list[tuple[str, list[float], str]], label_values=True):
    """categories마다 series 막대를 나란히 (막대 사이 2px 간격 느낌으로 흰 테두리)."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(categories))
    for k, (name, values, color) in enumerate(series):
        pos = x - 0.4 + width * (k + 0.5)
        ax.bar(pos, values, width, color=color, label=name, edgecolor="white", linewidth=1.5, zorder=3)
        if label_values:
            for xp, v in zip(pos, values):
                ax.text(xp, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, categories)


def top_legend(ax, ncol: int):
    ax.legend(frameon=False, ncol=ncol, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=9, borderaxespad=0)


def save(fig, path: Path):
    """제목 없이 저장한다 (README 소제목이 제목 역할). 위에 둔 범례가 잘리지 않게 bbox_inches="tight"."""
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.15)


def plot_all(fig_dir: Path, items: list[dict]) -> list[str]:
    """README에 넣는 그림: 테스트 분할별 이미지·텍스트·최종 정확도."""
    plt = setup_plot()
    fig_dir.mkdir(parents=True, exist_ok=True)
    splits = split_metrics(items)
    series = [(name, [splits[s][target]["Accuracy"] * 100 for s in TEST_SPLITS], color)
              for name, target, color in (("이미지", "image", COLORS[0]), ("텍스트", "text", COLORS[1]),
                                          ("최종", "final", COLORS[2]))]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, [f"{s.split('_')[0]}\n{SPLIT_NAMES[s]}" for s in TEST_SPLITS], series)
    style_axis(ax, 108)
    top_legend(ax, len(series))
    save(fig, fig_dir / "split_accuracy.png")
    plt.close(fig)
    return ["split_accuracy.png"]


# ---------------------------------------------------------------------------
# 묶음별 표
# ---------------------------------------------------------------------------
def case_accuracy(items, pred_key: str) -> dict:
    out = {}
    for t, i in CASES:
        sel = [r for r in items if (r["text_truth"], r["image_truth"]) == (t, i)]
        out[(t, i)] = sum(r[pred_key] == r["final_truth"] for r in sel) / len(sel) if sel else 0.0
    return out


def split_metrics(items) -> dict:
    return {s: {target: metrics_of([r for r in items if r["split"] == s], target) for target in ("image", "text", "final")}
            for s in TEST_SPLITS}


def qwen_summary(path: Path, items: list[dict]) -> dict:
    """팀원 Qwen 예측(final_predictions.csv)으로 같은 지표를 다시 계산한다. 문항이 우리와 같은지도 확인."""
    rows = read_csv(path)
    ours_ids = {r["item_id"] for r in items}
    if {r["item_id"] for r in rows} != ours_ids:
        raise SystemExit("팀원 예측 파일의 문항이 우리 통합 Test와 달라요.")
    final = {k: binary_metrics([r["final_truth"] == "FALSE" for r in rows], [r[col] == "FALSE" for r in rows])
             for k, col in QWEN_MODELS.items()}
    text = {"Qwen": binary_metrics([r["text_truth"] == "FALSE" for r in rows], [r["text_prediction"] == "FALSE" for r in rows]),
            "Text RAG": binary_metrics([r["text_truth"] == "FALSE" for r in rows], [r["text_rag_prediction"] == "FALSE" for r in rows]),
            "Selective": binary_metrics([r["text_truth"] == "FALSE" for r in rows],
                                        [r["text_selective_prediction"] == "FALSE" for r in rows])}
    image = {"Qwen": binary_metrics([r["image_truth"] == "FAKE" for r in rows], [r["baseline_image"] == "FAKE" for r in rows]),
             "Hybrid": binary_metrics([r["image_truth"] == "FAKE" for r in rows], [r["hybrid_image"] == "FAKE" for r in rows])}
    return {"final": final, "text": text, "image": image}


def shares_of(items: list[dict]) -> dict:
    """최종 오탐(정상 문항을 FALSE로 판정) 중 이미지를 FAKE로 판정한 문항의 비율."""
    false_alarms = [r for r in items if r["final_truth"] == "TRUE" and r["final_prediction"] == "FALSE"]
    return {"final_fp_image": sum(r["image_prediction"] == "FAKE" for r in false_alarms) / max(len(false_alarms), 1)}


def claims_of(ours, splits, shares, qwen) -> list[tuple[str, bool]]:
    """README '핵심 결과' 문장이 말하는 방향이 실제 결과와 맞는지 확인한다. 하나라도 틀리면 보고서를 만들지 않는다."""
    f, af = ours["final"], ours["always_false"]
    image_acc = {s: splits[s]["image"]["Accuracy"] for s in TEST_SPLITS}
    claims = [
        ("최종 Accuracy·Balanced Accuracy·Macro F1이 Always FALSE보다 높다",
         all(f[k] > af[k] for k in ("Accuracy", "Balanced Accuracy", "Macro F1"))),
        ("이미지 판별은 학습한 생성 모델의 분할(test1)에서 가장 높다", image_acc["test1_nyt_mj"] == max(image_acc.values())),
        ("DALL-E 3 분할(test2·3)의 이미지 Accuracy는 60% 미만(무작위 수준)이다",
         all(image_acc[s] < 0.6 for s in ("test2_bbc_dalle", "test3_cnn_dalle"))),
        ("최종 오탐의 절반 넘게 이미지 오탐이 들어 있다", shares["final_fp_image"] > 0.5),
    ]
    if qwen:
        gap = {t: ours[t]["Accuracy"] - max(m["Accuracy"] for m in qwen[t].values()) for t in ("text", "image")}
        claims += [
            ("최종 Accuracy·Balanced Accuracy·Macro F1이 Qwen A–E보다 모두 높고 FPR은 가장 낮다",
             all(f[k] > m[k] for m in qwen["final"].values() for k in ("Accuracy", "Balanced Accuracy", "Macro F1"))
             and all(f["FPR"] < m["FPR"] for m in qwen["final"].values())),
            ("텍스트 Accuracy가 Qwen 실험의 모든 텍스트 판별기보다 높고, 그 차이가 이미지 판별 차이보다 크다",
             gap["text"] > 0 and gap["text"] > gap["image"]),
        ]
    return claims


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="장성준 실험 보고서 만들기 (팀원 Qwen 실험과 같은 평가 기준)")
    parser.add_argument("--data", default=str(REPO_ROOT / "data"))
    parser.add_argument("--factcheck", default=str(REPO_ROOT / "results" / "장성준" / "factcheck_scores.csv"))
    parser.add_argument("--image-dir", default=str(REPO_ROOT / "data" / "univfd_norm"),
                        help="univfd_normalized.py 결과 폴더 (scores.csv, head.json)")
    parser.add_argument("--original-scores", default=str(REPO_ROOT / "results" / "장성준" / "scores.csv"),
                        help="원본 사진 UnivFD 점수 (비교용)")
    parser.add_argument("--qwen", default=None, help="팀원 Qwen 예측 final_predictions.csv (있으면 비교 표·그림 추가)")
    parser.add_argument("--unified", default=str(REPORTS / "data" / "unified_predictions.csv"),
                        help="통일 평가 세트 문항별 판정 (results/장성준/unified_eval.py 결과)")
    parser.add_argument("--baseline", default=None,
                        help="팀 공통 Qwen Baseline의 통일 평가 세트 예측 CSV (item_id + 예측 칸). 있으면 표에 Baseline 줄과 차이 칸 추가")
    parser.add_argument("--baseline-col", default="prediction", help="Baseline 파일에서 TRUE/FALSE 예측이 든 칸 이름")
    parser.add_argument("--commfor-info", default=str(REPO_ROOT / "results" / "장성준" / "commfor_norm_threshold.json"),
                        help="Exp 4 CommFor 기준값 정보 (results/장성준/commfor_norm.py threshold 결과)")
    parser.add_argument("--texture-info", default=str(REPO_ROOT / "results" / "장성준" / "commfor_texture_threshold.json"),
                        help="Exp 5 기준값 정보 (results/장성준/commfor_texture.py threshold 결과)")
    parser.add_argument("--multicrop-scores",
                        default=str(REPO_ROOT / "results" / "장성준" / "commfor384_multicrop_scores.csv"),
                        help="Exp 6 조각별 점수 (조각 수별 분석 표를 만든다)")
    parser.add_argument("--multicrop-info",
                        default=str(REPO_ROOT / "results" / "장성준" / "commfor_multicrop_threshold.json"),
                        help="Exp 6 기준값 정보 (results/장성준/commfor_multicrop.py threshold 결과)")
    parser.add_argument("--template", default=str(REPORTS / "README_template.md"))
    parser.add_argument("--readme", default=str(REPO_ROOT / "README.md"))
    parser.add_argument("--reports", default=str(REPORTS))
    args = parser.parse_args(argv)

    data, image_dir, reports = Path(args.data), Path(args.image_dir), Path(args.reports)
    head = json.loads((image_dir / "head.json").read_text(encoding="utf-8"))
    items = load_items(data, Path(args.factcheck), image_dir / "scores.csv", head["threshold"])
    orig_items = load_items(data, Path(args.factcheck), Path(args.original_scores), 0.5)
    qwen = qwen_summary(Path(args.qwen), items) if args.qwen else None
    ours = {target: metrics_of(items, target) for target in ("image", "text", "final")}
    ours["always_false"] = binary_metrics([r["final_truth"] == "FALSE" for r in items], [True] * len(items))
    ours["image_original"] = metrics_of(orig_items, "image")  # metrics.csv 참고용 (원본 이미지)
    splits = split_metrics(items)
    cases = case_accuracy(items, "final_prediction")

    # 데이터 파일
    out = reports / "data"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ITEM_FIELDS)
        writer.writeheader()
        writer.writerows({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]) for k in ITEM_FIELDS} for r in items)
    named = [("Image: UnivFD (normalized)", ours["image"]), ("Image: UnivFD (original)", ours["image_original"]),
             ("Text: Claude Haiku + web search", ours["text"]), ("Final: AND", ours["final"]),
             ("Final: Always FALSE", ours["always_false"])]
    if qwen:
        named += [(f"Qwen final {k}", m) for k, m in qwen["final"].items()]
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows({"Model": name, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}}
                         for name, m in named)
    with open(out / "split_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_accuracy", "text_accuracy", "final_accuracy", "final_balanced_accuracy", "final_fpr"])
        writer.writerows([s, *(round(splits[s][t]["Accuracy"], 6) for t in ("image", "text", "final")),
                          round(splits[s]["final"]["Balanced Accuracy"], 6), round(splits[s]["final"]["FPR"], 6)]
                         for s in TEST_SPLITS)
    with open(out / "case_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text_truth", "image_truth", "samples", "correct", "accuracy"])
        for t, i in CASES:
            sel = [r for r in items if (r["text_truth"], r["image_truth"]) == (t, i)]
            writer.writerow([t, i, len(sel), sum(r["final_prediction"] == r["final_truth"] for r in sel), round(cases[(t, i)], 6)])
    figures = plot_all(reports / "figures", items)

    # 통일 평가 세트 (Exp 1–6)
    unified_path = Path(args.unified)
    if not unified_path.exists():
        raise SystemExit(f"통일 평가 세트 판정이 없어요 ({unified_path}). python results/장성준/unified_eval.py 를 먼저 실행해 주세요.")
    unified = read_csv(unified_path)
    ctx = json.loads((unified_path.parent / "unified_context.json").read_text(encoding="utf-8"))
    baseline = read_baseline(Path(args.baseline), args.baseline_col, {r["item_id"] for r in unified}) if args.baseline else None
    usum = unified_summary(unified, baseline)
    ctx_split = context_split_stats(unified, ctx["threshold"])
    with open(out / "unified_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows({"Model": k, **{n: (round(v, 6) if isinstance(v, float) else v) for n, v in m.items()}}
                         for k, m in usum["metrics"].items())
    with open(out / "unified_type_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *UNIFIED_TYPES])
        writer.writerows([k, *(round(acc[t], 6) for t in UNIFIED_TYPES)] for k, acc in usum["types"].items())

    from commfor_multicrop import predictions_by_count  # 조각 수별 분석 (Exp 6 결과를 본 뒤, 기준값은 k마다 validation)
    crop_summary = crop_count_summary(predictions_by_count(read_csv(Path(args.multicrop_scores))), unified)
    shares = shares_of(items)
    failed = [c for c, ok in claims_of(ours, splits, shares, qwen) + claims_unified(usum, ctx_split)
              + claims_crop_count(crop_summary, usum) if not ok]
    if failed:
        raise SystemExit("보고서 문장이 결과와 맞지 않아요. reports/README_template.md를 고쳐 주세요:\n  - " + "\n  - ".join(failed))
    commfor_info = json.loads(Path(args.commfor_info).read_text(encoding="utf-8"))
    texture_info = json.loads(Path(args.texture_info).read_text(encoding="utf-8"))
    multicrop_info = json.loads(Path(args.multicrop_info).read_text(encoding="utf-8"))
    only4, only5, p45 = mcnemar(unified, "exp4", "exp5")
    only5b, only6, p56 = mcnemar(unified, "exp5", "exp6")
    values = (report_values(head, ours, splits, shares, qwen) | unified_values(usum, ctx, ctx_split)
              | commfor_values(commfor_info) | texture_values(texture_info) | multicrop_values(multicrop_info)
              | {"mc45_exp4_only": num(only4), "mc45_exp5_only": num(only5), "mc45_p": f"{p45:.3f}",
                 "mc56_exp5_only": num(only5b), "mc56_exp6_only": num(only6), "mc56_p": f"{p56:.3f}",
                 "table_crop_count": crop_count_table(crop_summary)})
    template = Path(args.template).read_text(encoding="utf-8")
    try:
        readme = render(template, values)
    except KeyError as e:
        key = str(e).strip("'")
        hint = (" 팀원 비교 부분은 --qwen 파일이 있어야 채울 수 있어요." if key.startswith(("qwen", "table_qwen")) else
                " Baseline 비교 부분은 --baseline 파일이 있어야 채울 수 있어요." if key.startswith("u_baseline") else "")
        raise SystemExit(f"보고서 틀의 <<{str(e).strip(chr(39))}>> 자리에 넣을 값이 없어요.{hint}") from None
    Path(args.readme).write_text(readme, encoding="utf-8")
    print(f"완료: {args.readme}, {out}, 그림 {len(figures)}장")
    return 0


def report_values(head, ours, splits, shares, qwen) -> dict:
    """README 틀에 들어갈 숫자와 표."""
    v = {"threshold": f"{head['threshold']:.2f}", "n_train": num(head["train"]),
         "table_final": final_table(ours, qwen), "table_detectors": detector_table(ours, qwen),
         "final_fp_image_share": pct(shares["final_fp_image"])}
    for target in ("image", "text", "final", "always_false"):
        for key in ("Accuracy", "Balanced Accuracy", "Macro F1", "Recall", "FPR"):
            v[f"{target}_{key.lower().replace(' ', '_')}"] = pct(ours[target][key])
    for s in TEST_SPLITS:
        v[f"{s.split('_')[0]}_image_acc"] = pct(splits[s]["image"]["Accuracy"])
    if qwen:
        for t in ("text", "image"):
            v[f"qwen_{t}_best_acc"] = pct(max(m["Accuracy"] for m in qwen[t].values()))
    return v


def texture_values(info: dict) -> dict:
    """README 틀의 Exp 5(무늬 조각) 기준값 자리 (results/장성준/commfor_texture_threshold.json)."""
    return {"cft_threshold": f"{info['threshold']:.3g}", "cft_val_accuracy": pct(info["val_accuracy"]),
            "cft_val_images": num(info["val_images"]), "cft_test_accuracy": pct(info["test_accuracy"]),
            "cft_test_moved": pct(info["test_moved_share"])}


def multicrop_values(info: dict) -> dict:
    """README 틀의 Exp 6(무늬 조각 5개 평균) 기준값 자리 (results/장성준/commfor_multicrop_threshold.json)."""
    return {"cfm_threshold": f"{info['threshold']:.3g}", "cfm_val_accuracy": pct(info["val_accuracy"]),
            "cfm_val_images": num(info["val_images"]), "cfm_test_accuracy": pct(info["test_accuracy"]),
            "cfm_test_full": pct(info["test_full_crops_share"]), "cfm_val_full": pct(info["val_full_crops_share"])}


def commfor_values(info: dict) -> dict:
    """README 틀의 CommFor(Exp 4) 기준값 자리 (results/장성준/commfor_norm_threshold.json)."""
    return {"cf_threshold": f"{info['threshold']:.3g}", "cf_val_accuracy": pct(info["val_accuracy"]),
            "cf_val_images": num(info["val_images"]), "cf_test_accuracy": pct(info["test_accuracy"])}


def unified_values(usum: dict, ctx: dict, ctx_split: dict) -> dict:
    """README 틀의 통일 평가 세트 자리: 표, 실험별 지표(u_<실험>_<지표>), 종류별 정확도(u_<실험>_<종류>), 맥락 모듈 값."""
    v = {"table_unified": unified_table(usum), "table_unified_types": unified_type_table(usum),
         "ctx_threshold": f"{ctx['threshold']:.3f}", "ctx_val_accuracy": pct(ctx["val_accuracy"]),
         "ctx_val_items": num(ctx["val_items"]), "ctx_tt_below_nyt": pct(ctx_split["test1_nyt_mj"]),
         "baseline_note": ("Baseline 대비 칸은 각 줄의 False F1에서 Qwen Baseline의 False F1을 뺀 값이다."
                           if "baseline" in usum["metrics"] else
                           "팀 공통 Qwen Baseline은 결과가 올라오면 `--baseline`으로 넣는다. "
                           "표에 Baseline 줄과 \"Baseline 대비 (False F1)\" 칸이 추가된다.")}
    others = [x for s, x in ctx_split.items() if not s.startswith("test1")]
    v["ctx_tt_below_low"], v["ctx_tt_below_high"] = pct(min(others)), pct(max(others))
    keys = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
            "ba": "Balanced Accuracy", "fpr": "FPR", "fnr": "FNR"}
    for name, m in usum["metrics"].items():
        short = "af" if name == "always_false" else name
        v.update({f"u_{short}_{k}": pct(m[key]) for k, key in keys.items()})
    for name, acc in usum["types"].items():
        short = "af" if name == "always_false" else name
        v.update({f"u_{short}_{t.lower()}": pct(a) for t, a in acc.items()})
    return v


if __name__ == "__main__":
    sys.exit(main())
