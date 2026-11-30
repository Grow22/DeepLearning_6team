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
    python reports/build_report.py
    python reports/build_report.py --qwen data/qwen/final_predictions.csv   # 팀원 Qwen 결과와 비교 표·그림 추가
결과:
    reports/data/*.csv     문항별 예측, 지표, 조합별·분할별 표 (글·사진 원문은 넣지 않음)
    reports/figures/*.png  그림
    README.md              보고서 (reports/README_template.md의 <<이름>> 자리에 숫자·표를 채운다)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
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
# 그림 색 (dataviz 기본 범주 순서: 파랑, 주황, 청록, 보라 …, 기준선은 회색)
COLORS = ["#257de0", "#f47230", "#00b894", "#7b61ff", "#e0457b"]
GRAY, INK, INK2, GRID, AXIS = "#9aa0a6", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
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


def auc(items, score_key: str, truth_key: str, pos: str) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([r[truth_key] == pos for r in items], [float(r[score_key]) for r in items]))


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


PERF_COLS = ["Accuracy", "Precision", "Recall", "F1", "Macro F1", "Balanced Accuracy", "FPR"]


def perf_table(named: list[tuple[str, dict]]) -> str:
    return md_table(["모델", "Accuracy", "Precision", "Recall", "F1", "Macro F1", "Balanced Acc.", "FPR"],
                    [[name, *(pct(m[c]) for c in PERF_COLS)] for name, m in named])


def confusion_table(named: list[tuple[str, dict]]) -> str:
    return md_table(["구분", "TP", "TN", "FP", "FN", "Specificity", "FNR"],
                    [[name, num(m["TP"]), num(m["TN"]), num(m["FP"]), num(m["FN"]), pct(m["Specificity"]), pct(m["FNR"])]
                     for name, m in named])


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


def save(fig, path: Path, title: str, subtitle: str = ""):
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.22 / height, title, fontsize=12.5, color=INK, ha="left", va="center")
    if subtitle:
        fig.text(0.01, 1 - 0.47 / height, subtitle, fontsize=9.5, color=INK2, ha="left", va="center")
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.75 if subtitle else 0.5) / height))
    fig.savefig(path, dpi=160, facecolor="white")


def plot_all(fig_dir: Path, ours: dict, items: list[dict], orig_items: list[dict], qwen: dict | None) -> list[str]:
    plt = setup_plot()
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    # 01 최종 판별 성능
    cols = ["Accuracy", "Balanced Accuracy", "Macro F1", "FPR"]
    series = [("우리 (UnivFD + Claude)", [ours["final"][c] * 100 for c in cols], COLORS[0])]
    if qwen:
        series += [(f"Qwen {k}", [qwen["final"][k][c] * 100 for c in cols], COLORS[i + 1])
                   for i, k in enumerate(["A", "D", "E"])]
    series.append(("Always FALSE", [ours["always_false"][c] * 100 for c in cols], GRAY))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, ["Accuracy", "Balanced Accuracy", "Macro F1", "FPR (낮을수록 좋음)"], series)
    style_axis(ax, 108)
    top_legend(ax, len(series))
    save(fig, fig_dir / "02_final_performance.png", "그림 02. 최종 판별 성능 (통합 Test 5,000문항)",
         "Qwen A·D·E는 팀원 qwen-mirage-experiment 브랜치의 예측으로 같은 지표를 다시 계산" if qwen else "")
    plt.close(fig)
    made.append("02_final_performance.png")

    # 02 글·사진 판별기 성능
    cols = ["Accuracy", "Precision", "Recall", "F1", "Macro F1"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, target, title, qkeys in ((axes[0], "text", "텍스트 판별 (FALSE = Positive)", [("Qwen 텍스트", "Qwen")]),
                                     (axes[1], "image", "이미지 판별 (FAKE = Positive)", [("Qwen 이미지", "Qwen"),
                                                                                       ("Image RAG + GenD", "Hybrid")])):
        name = "Claude Haiku + 웹 검색" if target == "text" else "UnivFD (정규화 이미지)"
        series = [(name, [ours[target][c] * 100 for c in cols], COLORS[0])]
        if qwen:
            series += [(label, [qwen[target][key][c] * 100 for c in cols], COLORS[i + 1])
                       for i, (label, key) in enumerate(qkeys)]
        grouped_bars(ax, cols, series)
        style_axis(ax, 108)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=30)
        top_legend(ax, len(series))
    save(fig, fig_dir / "01_detector_performance.png", "그림 01. 텍스트·이미지 판별기 성능 (통합 Test 5,000문항)")
    plt.close(fig)
    made.append("01_detector_performance.png")

    # 03 혼동행렬
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (target, title, neg, pos) in zip(axes, [("image", "이미지", "REAL", "FAKE"), ("text", "텍스트", "TRUE", "FALSE"),
                                                    ("final", "최종", "TRUE", "FALSE")]):
        m = ours[target]
        grid = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=grid.max() * 1.15)
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=11,
                    color="white" if v > grid.max() * 0.6 else INK)
        ax.set_xticks([0, 1], [f"예측 {neg}", f"예측 {pos}"])
        ax.set_yticks([0, 1], [f"실제 {neg}", f"실제 {pos}"])
        ax.set_title(f"{title} (정확도 {m['Accuracy'] * 100:.1f}%)", loc="left", fontsize=11, color=INK)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    save(fig, fig_dir / "03_confusion_matrices.png", "그림 03. 혼동행렬 — 행은 실제, 열은 예측")
    plt.close(fig)
    made.append("03_confusion_matrices.png")

    # 04 조합별 최종 정확도
    labels = [f"텍스트 {t}\n이미지 {i}" for t, i in CASES]
    series = [("우리", [case_accuracy(items, "final_prediction")[c] * 100 for c in CASES], COLORS[0])]
    if qwen:
        series += [(f"Qwen {k}", [qwen["case"][k][c] * 100 for c in CASES], COLORS[i + 1])
                   for i, k in enumerate(["A", "D", "E"])]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    grouped_bars(ax, labels, series)
    style_axis(ax, 108)
    top_legend(ax, len(series))
    save(fig, fig_dir / "04_case_accuracy.png", "그림 04. 정답 조합별 최종 정확도 (조합마다 1,250문항)")
    plt.close(fig)
    made.append("04_case_accuracy.png")

    # 05 분할별 정확도
    split_rows = split_metrics(items)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    series = [("이미지", [split_rows[s]["image"]["Accuracy"] * 100 for s in TEST_SPLITS], COLORS[0]),
              ("텍스트", [split_rows[s]["text"]["Accuracy"] * 100 for s in TEST_SPLITS], COLORS[1]),
              ("최종", [split_rows[s]["final"]["Accuracy"] * 100 for s in TEST_SPLITS], COLORS[2])]
    grouped_bars(ax, [f"{s.split('_')[0]}\n{SPLIT_NAMES[s]}" for s in TEST_SPLITS], series)
    style_axis(ax, 108)
    top_legend(ax, 3)
    save(fig, fig_dir / "05_split_accuracy.png", "그림 05. 테스트 분할별 정확도 (분할마다 1,000문항)")
    plt.close(fig)
    made.append("05_split_accuracy.png")

    # 06 원본 사진 vs 정규화 사진
    fig, ax = plt.subplots(figsize=(10, 4.4))
    orig_split, norm_split = split_metrics(orig_items), split_rows
    keys = [*TEST_SPLITS, "전체"]
    orig_vals = [orig_split[s]["image"]["Accuracy"] * 100 for s in TEST_SPLITS] + [metrics_of(orig_items, "image")["Accuracy"] * 100]
    norm_vals = [norm_split[s]["image"]["Accuracy"] * 100 for s in TEST_SPLITS] + [ours["image"]["Accuracy"] * 100]
    grouped_bars(ax, [k.split("_")[0] for k in keys], [("원본 이미지 (학습·시험 모두 원본, 기준 0.5)", orig_vals, AXIS),
                                                     ("정규화 이미지 (이 보고서)", norm_vals, COLORS[0])])
    style_axis(ax, 108)
    top_legend(ax, 2)
    save(fig, fig_dir / "06_image_original_vs_normalized.png", "그림 06. 이미지 판별 정확도 — 원본 이미지와 정규화 이미지")
    plt.close(fig)
    made.append("06_image_original_vs_normalized.png")
    return made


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
    case = {k: case_accuracy([{**r, "final_prediction": r[col]} for r in rows], "final_prediction")
            for k, col in QWEN_MODELS.items()}
    return {"final": final, "text": text, "image": image, "case": case}


def shares_of(items: list[dict], orig_items: list[dict]) -> dict:
    """문장에 쓰는 비율: 최종 오탐 중 이미지가 FAKE였던 비율, 놓친 거짓 텍스트 중 INSUFFICIENT 비율, AUC."""
    false_alarms = [r for r in items if r["final_truth"] == "TRUE" and r["final_prediction"] == "FALSE"]
    missed = [r for r in items if r["text_truth"] == "FALSE" and r["text_prediction"] == "TRUE"]
    return {"final_fp_image": sum(r["image_prediction"] == "FAKE" for r in false_alarms) / max(len(false_alarms), 1),
            "final_fp_text": sum(r["text_prediction"] == "FALSE" for r in false_alarms) / max(len(false_alarms), 1),
            "text_missed_insufficient": sum(r["text_verdict"] == "INSUFFICIENT" for r in missed) / max(len(missed), 1),
            "auc_norm": auc(items, "image_score", "image_truth", "FAKE"),
            "auc_orig": auc(orig_items, "image_score", "image_truth", "FAKE")}


def claims_of(ours, splits, orig, cases, shares, qwen) -> list[tuple[str, bool]]:
    """README 문장이 말하는 방향이 실제 결과와 맞는지 확인한다. 하나라도 틀리면 보고서를 만들지 않는다."""
    f, af = ours["final"], ours["always_false"]
    dalle, sdxl = ("test2_bbc_dalle", "test3_cnn_dalle"), ("test4_bbc_sdxl", "test5_cnn_sdxl")
    drops = sorted(TEST_SPLITS, key=lambda s: orig[s]["image"]["Accuracy"] - splits[s]["image"]["Accuracy"], reverse=True)
    claims = [
        ("최종 Accuracy·Balanced Accuracy·Macro F1이 Always FALSE보다 높다",
         all(f[k] > af[k] for k in ("Accuracy", "Balanced Accuracy", "Macro F1"))),
        ("이미지 판별은 test1에서 가장 높다",
         all(splits["test1_nyt_mj"]["image"]["Accuracy"] >= splits[s]["image"]["Accuracy"] for s in TEST_SPLITS)),
        ("DALL-E 3 분할의 이미지 Accuracy는 60% 미만이다", all(splits[s]["image"]["Accuracy"] < 0.6 for s in dalle)),
        ("SDXL 분할은 AI 이미지의 85% 넘게 탐지하지만 실제 이미지의 절반 이상을 AI로 판정한다",
         all(splits[s]["image"]["Recall"] > 0.85 and splits[s]["image"]["Specificity"] < 0.5 for s in sdxl)),
        ("텍스트 FPR이 이미지 FPR보다 낮다", ours["text"]["FPR"] < ours["image"]["FPR"]),
        ("거짓 텍스트 탐지율(Recall)이 정상 텍스트 정분류율(Specificity)보다 낮다",
         ours["text"]["Recall"] < ours["text"]["Specificity"]),
        ("최종 오탐의 대부분은 이미지 판정에서 나온다", shares["final_fp_image"] > 0.5),
        ("놓친 거짓 텍스트의 대부분은 INSUFFICIENT 판정이다", shares["text_missed_insufficient"] > 0.5),
        ("정상 조합(TRUE/REAL)이 가장 낮고, 둘 다 허위인 조합(FALSE/FAKE)이 가장 높다",
         min(cases, key=cases.get) == ("TRUE", "REAL") and max(cases, key=cases.get) == ("FALSE", "FAKE")),
        ("정규화 이미지가 원본보다 Accuracy와 AUC가 낮다",
         ours["image"]["Accuracy"] < ours["image_original"]["Accuracy"] and shares["auc_norm"] < shares["auc_orig"]),
        ("원본 대비 하락은 BBC 분할(test2, test4)에서 가장 크다", set(drops[:2]) == {"test2_bbc_dalle", "test4_bbc_sdxl"}),
    ]
    if qwen:
        q = qwen["final"].values()
        claims += [
            ("최종 Accuracy·Balanced Accuracy·Macro F1이 Qwen A–E보다 모두 높고 FPR은 가장 낮다",
             all(f[k] > m[k] for m in q for k in ("Accuracy", "Balanced Accuracy", "Macro F1")) and all(f["FPR"] < m["FPR"] for m in q)),
            ("Qwen 실험에서 Balanced Accuracy가 가장 높은 모델은 A다",
             max(qwen["final"], key=lambda k: qwen["final"][k]["Balanced Accuracy"]) == "A"),
            ("Qwen D의 최종 Recall은 우리보다 높다", qwen["final"]["D"]["Recall"] > f["Recall"]),
            ("텍스트·이미지 Accuracy가 Qwen 텍스트, Image RAG + GenD보다 높다",
             ours["text"]["Accuracy"] > qwen["text"]["Qwen"]["Accuracy"]
             and ours["image"]["Accuracy"] > qwen["image"]["Hybrid"]["Accuracy"]),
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
    ours["image_original"] = metrics_of(orig_items, "image")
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
    figures = plot_all(reports / "figures", ours, items, orig_items, qwen)

    failed = [c for c, ok in claims_of(ours, splits, split_metrics(orig_items), cases, shares_of(items, orig_items), qwen) if not ok]
    if failed:
        raise SystemExit("보고서 문장이 결과와 맞지 않아요. reports/README_template.md를 고쳐 주세요:\n  - " + "\n  - ".join(failed))
    values = report_values(head, items, orig_items, ours, splits, cases, qwen)
    template = Path(args.template).read_text(encoding="utf-8")
    try:
        readme = render(template, values)
    except KeyError as e:
        hint = " 팀원 비교 부분은 --qwen 파일이 있어야 채울 수 있어요." if str(e).strip("'").startswith(("qwen", "table_qwen")) else ""
        raise SystemExit(f"보고서 틀의 <<{str(e).strip(chr(39))}>> 자리에 넣을 값이 없어요.{hint}") from None
    Path(args.readme).write_text(readme, encoding="utf-8")
    print(f"완료: {args.readme}, {out}, 그림 {len(figures)}장")
    return 0


def _unique_text_accuracy(items: list[dict]) -> float:
    """고유 텍스트 기준 정확도 (같은 텍스트가 여러 문항에 나와도 한 번만 센다)."""
    seen = {}
    for r in items:
        seen[r["text_id"]] = r["text_prediction"] == r["text_truth"]
    return sum(seen.values()) / len(seen)


def report_values(head, items, orig_items, ours, splits, cases, qwen) -> dict:
    """README 틀에 들어갈 숫자와 표."""
    verdicts = Counter((r["text_truth"], r["text_verdict"]) for r in items)
    v = {
        "threshold": f"{head['threshold']:.2f}", "c_value": head["C"], "val_auc": f"{head['val_auc']:.4f}",
        "val_acc_t": pct(head["val_acc_at_threshold"]), "val_acc_05": pct(head["val_acc_at_0.5"]),
        "n_train": num(head["train"]), "n_val": num(head["validation"]), "n_test_images": num(head["test"]),
        "img_auc": f"{auc(items, 'image_score', 'image_truth', 'FAKE'):.4f}",
        "img_auc_orig": f"{auc(orig_items, 'image_score', 'image_truth', 'FAKE'):.4f}",
        "text_auc": f"{auc(items, 'text_p_false', 'text_truth', 'FALSE'):.4f}",
        "table_image": perf_table([("UnivFD (정규화 이미지)", ours["image"])]),
        "table_text": perf_table([("Claude Haiku 5.5 + 웹 검색", ours["text"])]),
        "table_final": perf_table([("UnivFD + Claude (AND)", ours["final"]), ("Always FALSE", ours["always_false"])]),
        "table_confusion": confusion_table([("이미지", ours["image"]), ("텍스트", ours["text"]), ("최종", ours["final"]),
                                            ("Always FALSE", ours["always_false"])]),
        "table_cases": md_table(["텍스트 / 이미지", "문항 수", "정답 수", "최종 Accuracy"],
                                [[f"{t}/{i}", "1,250", num(round(cases[(t, i)] * 1250)), pct(cases[(t, i)])] for t, i in CASES]),
        "table_splits": md_table(["분할", "출처 / 생성 모델", "이미지 Acc.", "텍스트 Acc.", "최종 Acc.", "최종 Balanced Acc.", "최종 FPR"],
                                 [[s, SPLIT_NAMES[s], *(pct(splits[s][t]["Accuracy"]) for t in ("image", "text", "final")),
                                   pct(splits[s]["final"]["Balanced Accuracy"]), pct(splits[s]["final"]["FPR"])]
                                  for s in TEST_SPLITS], "---|---|" + "|".join(["---:"] * 5)),
        "table_image_ref": md_table(["입력 이미지", "Accuracy", "AUC", "Recall (AI를 AI로)", "Specificity (실제를 실제로)"],
                                    [["원본 (학습·시험 모두 원본, 기준 0.5)", pct(ours["image_original"]["Accuracy"]),
                                      f"{auc(orig_items, 'image_score', 'image_truth', 'FAKE'):.4f}",
                                      pct(ours["image_original"]["Recall"]), pct(ours["image_original"]["Specificity"])],
                                     ["정규화 (이 보고서)", pct(ours["image"]["Accuracy"]),
                                      f"{auc(items, 'image_score', 'image_truth', 'FAKE'):.4f}",
                                      pct(ours["image"]["Recall"]), pct(ours["image"]["Specificity"])]]),
        "table_verdicts": md_table(["텍스트 정답", "판정 TRUE", "판정 FALSE", "판정 INSUFFICIENT"],
                                   [[t, *(num(verdicts[(t, k)]) for k in ("TRUE", "FALSE", "INSUFFICIENT"))]
                                    for t in ("TRUE", "FALSE")]),
    }
    for target in ("image", "text", "final", "always_false", "image_original"):
        for key in ("Accuracy", "Precision", "Recall", "F1", "Macro F1", "Balanced Accuracy", "FPR", "Specificity", "FNR"):
            v[f"{target}_{key.lower().replace(' ', '_')}"] = pct(ours[target][key])
        for key in ("TP", "TN", "FP", "FN"):
            v[f"{target}_{key.lower()}"] = num(ours[target][key])
    for (t, i), acc in cases.items():
        v[f"case_{t.lower()}_{i.lower()}"] = pct(acc)
    for s in TEST_SPLITS:
        key = s.split("_")[0]
        for target in ("image", "text", "final"):
            v[f"{key}_{target}_acc"] = pct(splits[s][target]["Accuracy"])
    insufficient = sum(r["text_verdict"] == "INSUFFICIENT" for r in items)
    v["insufficient_rate"] = pct(insufficient / len(items))
    v["text_unique_acc"] = pct(_unique_text_accuracy(items))
    orig_splits = split_metrics(orig_items)
    for s in TEST_SPLITS:
        key = s.split("_")[0]
        v[f"{key}_image_recall"] = pct(splits[s]["image"]["Recall"])
        v[f"{key}_image_specificity"] = pct(splits[s]["image"]["Specificity"])
        v[f"{key}_final_balanced"] = pct(splits[s]["final"]["Balanced Accuracy"])
        v[f"{key}_final_fpr"] = pct(splits[s]["final"]["FPR"])
        v[f"{key}_image_acc_orig"] = pct(orig_splits[s]["image"]["Accuracy"])
    text_accs = [splits[s]["text"]["Accuracy"] for s in TEST_SPLITS]
    v["text_split_min"], v["text_split_max"] = pct(min(text_accs)), pct(max(text_accs))
    shares = shares_of(items, orig_items)
    v["text_missed_insufficient_share"] = pct(shares["text_missed_insufficient"])
    v["final_fp_image_share"] = pct(shares["final_fp_image"])
    v["final_fp_text_share"] = pct(shares["final_fp_text"])
    v["norm_drop"] = f"{(ours['image_original']['Accuracy'] - ours['image']['Accuracy']) * 100:.2f}%"
    if qwen:
        v["image_gap_vs_hybrid"] = f"{(ours['image']['Accuracy'] - qwen['image']['Hybrid']['Accuracy']) * 100:.2f}%"
        v["balanced_gap_vs_qwen_a"] = f"{(ours['final']['Balanced Accuracy'] - qwen['final']['A']['Balanced Accuracy']) * 100:.2f}%"
    if qwen:
        v["table_qwen_final"] = perf_table([("우리: UnivFD + Claude", ours["final"])] +
                                           [(f"Qwen {k}", qwen["final"][k]) for k in QWEN_MODELS] +
                                           [("Always FALSE", ours["always_false"])])
        v["table_qwen_detectors"] = md_table(
            ["판별기", "Accuracy", "Macro F1", "Balanced Acc.", "FPR"],
            [["텍스트: Claude Haiku + 웹 검색 (우리)", *(pct(ours["text"][c]) for c in ("Accuracy", "Macro F1", "Balanced Accuracy", "FPR"))],
             *[[f"텍스트: {name} (Qwen 실험)", *(pct(qwen["text"][key][c]) for c in ("Accuracy", "Macro F1", "Balanced Accuracy", "FPR"))]
               for name, key in (("Qwen", "Qwen"), ("Text RAG", "Text RAG"), ("Selective Text RAG", "Selective"))],
             ["이미지: UnivFD 정규화 (우리)", *(pct(ours["image"][c]) for c in ("Accuracy", "Macro F1", "Balanced Accuracy", "FPR"))],
             *[[f"이미지: {name} (Qwen 실험)", *(pct(qwen["image"][key][c]) for c in ("Accuracy", "Macro F1", "Balanced Accuracy", "FPR"))]
               for name, key in (("Qwen", "Qwen"), ("Image RAG + GenD", "Hybrid"))]])
        for k in QWEN_MODELS:
            for key in ("Accuracy", "Balanced Accuracy", "Macro F1", "FPR", "Recall"):
                v[f"qwen_{k.lower()}_{key.lower().replace(' ', '_')}"] = pct(qwen["final"][k][key])
        v["qwen_text_acc"] = pct(qwen["text"]["Qwen"]["Accuracy"])
        v["qwen_image_acc"] = pct(qwen["image"]["Hybrid"]["Accuracy"])
    return v


if __name__ == "__main__":
    sys.exit(main())
