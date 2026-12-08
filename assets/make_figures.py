"""README 그림을 만든다: assets/pipeline.png (최종 모델 흐름), assets/baseline_comparison.png (Baseline 비교)

숫자는 시연 프로그램과 같은 파일(demo/profiles/exp5.json, baseline.json)에서 읽어 서로 어긋나지 않게 한다.
색도 시연 화면과 같다 (Baseline 회색, 제안 모델 파랑).
흐름 그림을 Mermaid 대신 그림으로 두는 까닭: GitHub의 Mermaid는 한글 상자 이름을 글자 중간에서 줄바꿈하고 확대 버튼이 상자를 가린다.

사용: python assets/make_figures.py   (저장소 맨 위 폴더에서, matplotlib 필요)
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "assets" / "baseline_comparison.png"

INK, INK2, INK3 = "#1c2433", "#5e6778", "#8a93a3"
GRID, AXIS = "#e6eaf0", "#d6dce5"
BASE, OURS = "#8a93a3", "#1757ac"   # demo/static/app.css의 --base-mark, --ours

METRICS = [("accuracy", "Accuracy", ""), ("false_precision", "Precision", ""), ("false_recall", "Recall", ""),
           ("false_f1", "F1", ""), ("balanced_accuracy", "Bal. Acc.", ""), ("fpr", "FPR", "낮을수록 좋음")]
TYPES = [("TT", "실제 뉴스"), ("TT_x", "맥락 불일치"), ("TF", "거짓 텍스트"), ("FT", "AI 이미지"), ("FF", "둘 다 가짜")]

DPI = 200
BAR_PX, GAP_PX, ROUND_PX = 24, 6, 4   # 화면 크기 기준 (막대 24px, 두 막대 사이 6px: 숫자끼리 겹치지 않게, 끝 둥글기 4px)


def one_decimal(v):
    """시연 화면(JS toFixed)과 같은 반올림: 88.25 → 88.3 (파이썬 기본 반올림은 88.2)."""
    return str(Decimal(v).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load(name):
    return json.loads((REPO / "demo" / "profiles" / f"{name}.json").read_text(encoding="utf-8"))


def rounded_bar(ax, x, w, h, color, r):
    """아래는 각지고 위 끝만 둥근 막대 (데이터 좌표: x, 폭 w, 높이 h, 둥글기 r=(가로, 세로))."""
    rx, ry = min(r[0], w / 2), min(r[1], h / 2) if h > 0 else 0
    verts = [(x, 0), (x, h - ry), (x, h), (x + rx, h), (x + w - rx, h), (x + w, h), (x + w, h - ry), (x + w, 0), (x, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
             MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none"))


def panel(ax, fig, title, groups, base_vals, ours_vals):
    n = len(groups)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 108)
    # 화면 px → 데이터 좌표 변환 (막대 폭·간격·둥글기를 px로 맞추기 위해)
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    px_x = (n) / (bbox.width / DPI * 100)          # 화면 1px(=0.01인치)당 x 데이터 크기
    px_y = 108 / (bbox.height / DPI * 100)
    w, g, r = BAR_PX * px_x, GAP_PX * px_x, (ROUND_PX * px_x, ROUND_PX * px_y)
    for y in (25, 50, 75, 100):
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
    ax.axhline(0, color=AXIS, lw=1.0, zorder=3)
    for i, (b, o) in enumerate(zip(base_vals, ours_vals)):
        xb, xo = i - g / 2 - w, i + g / 2
        rounded_bar(ax, xb, w, b, BASE, r)
        rounded_bar(ax, xo, w, o, OURS, r)
        ax.text(xb + w / 2, b + 1.6, one_decimal(b), ha="center", va="bottom", fontsize=8.2, color=INK2)
        ax.text(xo + w / 2, o + 1.6, one_decimal(o), ha="center", va="bottom", fontsize=9.4, color=INK, fontweight="bold")
    ax.set_xticks(range(n))
    ax.set_xticklabels([""] * n)
    for i, (main, sub) in enumerate(groups):
        ax.text(i, -6, main, ha="center", va="top", fontsize=9.8, color=INK, fontweight="bold")
        if sub:
            ax.text(i, -16, sub, ha="center", va="top", fontsize=8.2, color=INK3)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", length=0, labelsize=8.4, labelcolor=INK3, pad=4)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=12)


def box(ax, x, y, w, h, fill, edge, lw=1.0, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw))


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=INK2,
                                 shrinkA=0, shrinkB=0))


def stage(ax, x, y, w, h, num, title, model):
    """단계 상자: 왼쪽 위에 번호 동그라미, 그 오른쪽에 단계 이름(굵게)과 모델 이름."""
    box(ax, x, y, w, h, "white", OURS, lw=1.3)
    ty, my = y + h / 2 + 1.25, y + h / 2 - 1.35
    ax.add_patch(Circle((x + 2.6, ty), 1.15, facecolor=OURS, edgecolor="none"))
    ax.text(x + 2.6, ty - 0.05, num, ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    ax.text(x + 4.7, ty, title, ha="left", va="center", fontsize=11.5, color=INK, fontweight="bold")
    ax.text(x + 4.7, my, model, ha="left", va="center", fontsize=9.8, color=INK2)


def pill(ax, cx, cy, label):
    box(ax, cx - 5, cy - 2.9, 10, 5.8, "white", INK, lw=1.3, r=2.9)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=10.5, color=INK, fontweight="bold")


def edge_label(ax, x, y, text, ha="center", va="bottom"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=9.2, color=INK2)


def pipeline():
    """README 맨 위 흐름 그림 (assets/pipeline.png). 좌표 1 = 0.1인치."""
    fig = plt.figure(figsize=(9.6, 3.3), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 96)
    ax.set_ylim(0, 33)
    ax.axis("off")
    mid = 22.5
    # 입력
    box(ax, 0.6, mid - 4, 12.2, 8, "#f3f5f8", INK3)
    ax.text(6.7, mid + 1.3, "뉴스", ha="center", va="center", fontsize=11.5, color=INK, fontweight="bold")
    ax.text(6.7, mid - 1.4, "사진 + 캡션", ha="center", va="center", fontsize=9.8, color=INK2)
    # 1·2단계 (동시에)
    gx, gy, gw, gh = 17.2, 13.6, 28.6, 17.8
    box(ax, gx, gy, gw, gh, "#f1f5fb", "none", r=1.2)
    ax.text(gx + 0.4, gy + gh + 0.85, "동시에 실행", ha="left", va="center", fontsize=8.8, color=INK3)
    stage(ax, gx + 1.4, mid + 0.5, gw - 2.8, 7.0, "1", "AI 생성 이미지 탐지", "Community Forensics 384")
    stage(ax, gx + 1.4, mid - 7.5, gw - 2.8, 7.0, "2", "텍스트 사실 검증", "Claude Haiku 5.5 + 웹 검색")
    arrow(ax, (12.8, mid), (gx, mid))
    # 3단계
    sx, sw = 55.0, 23.0
    stage(ax, sx, mid - 4, sw, 8.0, "3", "이미지–텍스트 정합성", "CLIP ViT-L/14")
    arrow(ax, (gx + gw, mid), (sx, mid))
    edge_label(ax, (gx + gw + sx) / 2, mid + 0.9, "둘 다 통과")
    # 결과
    pill(ax, 90.4, mid, "TRUE")
    arrow(ax, (sx + sw, mid), (85.4, mid))
    edge_label(ax, (sx + sw + 85.4) / 2, mid + 0.9, "일치")
    for cx, top, text in ((gx + gw / 2, gy, "하나라도 탐지"), (sx + sw / 2, mid - 4, "불일치")):
        pill(ax, cx, 5.3, "FALSE")
        arrow(ax, (cx, top), (cx, 8.2))
        edge_label(ax, cx + 1.1, (top + 8.2) / 2, text, ha="left", va="center")
    out = REPO / "assets" / "pipeline.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    print("saved", out.relative_to(REPO))


def main():
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    pipeline()
    ours, base = load("exp5"), load("baseline")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=DPI, gridspec_kw={"width_ratios": [6, 5], "wspace": 0.12})
    fig.subplots_adjust(left=0.045, right=0.995, top=0.80, bottom=0.17)
    panel(axes[0], fig, "그림 1  전체 지표 (양성 = FALSE)",
          [(label, sub) for _, label, sub in METRICS],
          [base["metrics"][k] for k, _, _ in METRICS], [ours["metrics"][k] for k, _, _ in METRICS])
    panel(axes[1], fig, "그림 2  뉴스 종류별 정확도",
          [(label, key) for key, label in TYPES],
          [base["type_accuracy"][k] for k, _ in TYPES], [ours["type_accuracy"][k] for k, _ in TYPES])
    # 범례 (위 왼쪽) + 평가 세트
    fig.text(0.045, 0.955, "■", color=BASE, fontsize=11, va="center")
    fig.text(0.064, 0.955, "Baseline (Qwen3-VL-2B)", color=INK2, fontsize=9.8, va="center")
    fig.text(0.245, 0.955, "■", color=OURS, fontsize=11, va="center")
    fig.text(0.264, 0.955, f"제안 모델 ({ours['name']})", color=INK2, fontsize=9.8, va="center")
    fig.text(0.995, 0.955, "통일 평가 세트 test 6,250문항 (%)", color=INK3, fontsize=8.8, va="center", ha="right")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    print("saved", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
