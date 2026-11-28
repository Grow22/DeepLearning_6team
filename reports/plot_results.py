
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

# 상세 분석 데이터 불러오기
metrics = pd.read_csv(DATA / "detailed_metrics.csv", index_col=0)
text = pd.read_csv(DATA / "text_metrics.csv", index_col=0)
image = pd.read_csv(DATA / "image_metrics.csv", index_col=0)
confusion = pd.read_csv(DATA / "confusion_results.csv", index_col=0)
cases = pd.read_csv(DATA / "case_details.csv")
splits = pd.read_csv(DATA / "split_details.csv")
stages = pd.read_csv(DATA / "image_stage_details.csv", index_col=0)
similarity = pd.read_csv(DATA / "text_similarity_details.csv", index_col=0)
improvement = pd.read_csv(DATA / "improvement_details.csv", index_col=0)

MODELS = ["A", "B", "C", "D", "E"]

# 그래프 공통 스타일
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

COLORS = [
    "#477CA8",
    "#DF9A50",
    "#429581",
    "#9D78BC",
    "#CF6B69"
]

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(
        FIGURES / filename,
        dpi=220,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", filename)


def percent_bar(frame, title, filename, figsize=(11, 5)):

    fig, ax = plt.subplots(figsize=figsize)

    (frame * 100).plot(
        kind="bar",
        ax=ax,
        color=COLORS[:len(frame.columns)],
        width=0.78,
        rot=0
    )

    ax.set_title(title, pad=18)
    ax.set_xlabel("")
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=8,
            padding=3
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(len(frame.columns), 5),
        frameon=False
    )

    save(fig, filename)


def heatmap(frame, title, filename):

    values = frame.to_numpy() * 100

    fig, ax = plt.subplots(
        figsize=(10, max(4, len(frame) * 0.9))
    )

    im = ax.imshow(
        values,
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax.set_xticks(range(len(frame.columns)))
    ax.set_xticklabels(frame.columns)

    ax.set_yticks(range(len(frame.index)))
    ax.set_yticklabels(frame.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isfinite(value):
                ax.text(
                    j, i, f"{value:.2f}%",
                    ha="center",
                    va="center",
                    color="white" if value > 60 else "#172B4D"
                )

    ax.set_title(title, pad=18)

    colorbar = fig.colorbar(im, ax=ax)
    colorbar.ax.yaxis.set_major_formatter(
        PercentFormatter(100)
    )

    save(fig, filename)


# ==========================================
# 01. 전체 모델 성능
# ==========================================

percent_bar(
    metrics[
        ["Accuracy", "Balanced Accuracy", "Macro F1"]
    ],
    "Overall Model Performance",
    "01_model_performance.png",
    figsize=(13, 6)
)


# ==========================================
# 02. 텍스트 개별 성능
# ==========================================

percent_bar(
    text[
        ["Accuracy", "Precision", "Recall", "F1", "Macro F1"]
    ],
    "Text Classification Performance",
    "02_text_performance.png",
    figsize=(13, 6)
)


# ==========================================
# 03. 이미지 개별 성능
# ==========================================

percent_bar(
    image[
        ["Accuracy", "Precision", "Recall", "F1", "Macro F1"]
    ],
    "Image Classification Performance",
    "03_image_performance.png",
    figsize=(11, 6)
)


# ==========================================
# 04. 모델별 Confusion Matrix
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(13, 9))

for ax, (name, row) in zip(
    axes.flat,
    confusion.iterrows()
):

    matrix = np.array([
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ], dtype=int)

    ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=3750
    )

    for i in range(2):
        for j in range(2):

            count = matrix[i, j]
            ratio = count / matrix[i].sum()

            ax.text(
                j, i,
                f"{count:,}\n({ratio:.1%})",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if count > 2200 else "#172B4D"
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["TRUE", "FALSE"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["TRUE", "FALSE"])

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Model {name}")

fig.suptitle(
    "Confusion Matrices",
    fontsize=18,
    fontweight="bold"
)

save(fig, "04_confusion_matrices.png")


# ==========================================
# 05. 진위 조합별 정확도
# ==========================================

case_table = cases.pivot(
    index=["Text", "Image"],
    columns="Model",
    values="Accuracy"
)

case_table = case_table.reindex([
    ("TRUE", "REAL"),
    ("TRUE", "FAKE"),
    ("FALSE", "REAL"),
    ("FALSE", "FAKE")
])

case_table.index = [
    f"Text {t} / Image {i}"
    for t, i in case_table.index
]

heatmap(
    case_table,
    "Accuracy by Text and Image Ground Truth",
    "05_case_accuracy.png"
)


# ==========================================
# 06. 데이터셋별 성능
# ==========================================

split_table = splits.pivot(
    index="Dataset",
    columns="Model",
    values="Accuracy"
)

heatmap(
    split_table,
    "Accuracy Across Five Test Splits",
    "06_split_accuracy.png"
)


# ==========================================
# 07. Image RAG / GenD 사용률
# ==========================================

stage_plot = stages[
    ["Ratio", "Accuracy"]
].rename(columns={
    "Ratio": "Share of test items",
    "Accuracy": "Accuracy within routed subset"
})

stage_plot.index = [
    f"{name}\n(n={int(stages.loc[name, 'Count']):,})"
    for name in stage_plot.index
]

percent_bar(
    stage_plot,
    "Image Hybrid Routing and Subset Accuracy",
    "07_image_routing.png"
)


# ==========================================
# 08. Text RAG 검색 유사도 분포
# ==========================================

fig, ax = plt.subplots(figsize=(11, 5))

bars = ax.bar(
    similarity.index,
    similarity["Count"],
    color=COLORS[0]
)

ax.bar_label(
    bars,
    fmt="%d",
    padding=4
)

ax.set_title("Text Retrieval Similarity Distribution")
ax.set_xlabel("Top-1 cosine similarity")
ax.set_ylabel("Number of test items")
ax.set_ylim(0, similarity["Count"].max() * 1.15)
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)

save(fig, "08_text_similarity_distribution.png")


# ==========================================
# 09. 검색 유사도별 텍스트 정확도
# ==========================================

sim_plot = similarity[
    ["Baseline", "RAG", "Selective"]
].copy()

sim_plot.index = [
    f"{name}\n(n={int(similarity.loc[name, 'Count']):,})"
    for name in sim_plot.index
]

percent_bar(
    sim_plot,
    "Text Accuracy by Retrieval Similarity",
    "09_text_similarity_accuracy.png",
    figsize=(14, 6)
)


# ==========================================
# 10. Baseline 대비 개선 및 악화
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(improvement))

bars1 = ax.bar(
    x - 0.19,
    improvement["Improved"],
    width=0.38,
    color=COLORS[2],
    label="Improved"
)

bars2 = ax.bar(
    x + 0.19,
    improvement["Worsened"],
    width=0.38,
    color=COLORS[4],
    label="Worsened"
)

ax.bar_label(bars1, padding=4)
ax.bar_label(bars2, padding=4)

ax.set_xticks(x)
ax.set_xticklabels(improvement.index)

ax.set_title("Prediction Changes Compared with Baseline A")
ax.set_ylabel("Number of test items")
ax.set_ylim(0, improvement["Improved"].max() * 1.15)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)

save(fig, "10_prediction_changes.png")


# ==========================================
# 11. 허위 탐지율 및 정상 콘텐츠 오탐률
# ==========================================

percent_bar(
    metrics[
        ["Recall", "FPR", "Specificity"]
    ],
    "False Content Detection and False Positive Rate",
    "11_false_positive_analysis.png",
    figsize=(13, 6)
)

print("\nAll figures generated successfully.")
