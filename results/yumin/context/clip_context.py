#!/usr/bin/env python3
"""③ 맥락 판정 (CLIP 유사도): 통일 평가 세트에서 사진과 글이 같은 사건인지 본다.

장성준 님 match_clip.py와 같은 CLIP ViT-L/14(ONNX)를 쓰고, 분류기 없이 사진·글 코사인 유사도만 쓴다.
(장성준 님 결과에서 유사도만 써도 분류기와 AUC가 거의 같았다: hard 0.911 vs 0.910)

- 점수: mismatch_score = 1 - cosine (클수록 "다른 사건")
- 기준값: unified_val의 TT(같은 사건) vs TT_x(다른 사건)에서 균형 정확도가 가장 높은 값을 한 번 정한다.
- 시험: unified_test에 같은 기준값을 그대로 쓴다. 채점은 TT vs TT_x로 한다.
  (TF·FT·FF는 모두 같은 사건의 글이라 정답이 "맞음"이다. 점수는 같이 저장해 둔다.)
- 사진은 원본(image_path)을 쓴다. 맥락 판정은 사진 내용을 봐야 해서 256 가운데 자르기를 쓰지 않는다.

실행 (저장소 맨 위 폴더에서, prepare_all.py를 먼저 실행):
    pip install openvino onnxruntime huggingface_hub tokenizers scikit-learn pillow numpy
    python results/yumin/context/clip_context.py
결과:
    results/yumin/context/scores_clip_context.csv   문항마다 cosine, mismatch_score, pred
    results/yumin/context/metrics_clip_context.md    결과 표
    data/context/                                   특징 캐시 (깃에 안 올림)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "results" / "장성준"))
import univfd  # noqa: E402
import match_clip  # noqa: E402

DATA = REPO_ROOT / "data"
CACHE = DATA / "context"


def read(name: str) -> list[dict]:
    with open(DATA / "ai_photos" / f"{name}.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cosine(rows: list[dict], tag: str, model, encode) -> np.ndarray:
    paths = sorted({r["image_path"] for r in rows})
    img = univfd.embed(f"{tag}-photos", paths, lambda k: univfd.open_rgb(DATA / "ai_photos" / paths[k]),
                       model, CACHE / "features")
    index = {p: i for i, p in enumerate(paths)}
    img = univfd.l2(img)[[index[r["image_path"]] for r in rows]]
    txt = univfd.l2(match_clip.embed_texts([r["text"] for r in rows], encode, CACHE / f"{tag}-texts.npz"))
    return (img * txt).sum(axis=1)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def pick_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """균형 정확도((맞음 정답률 + 안 맞음 정답률) / 2)가 가장 높은 기준값."""
    best_t, best = 0.5, -1.0
    for t in np.unique(s):
        pred = s >= t
        bal = ((~pred[y == 0]).mean() + pred[y == 1].mean()) / 2
        if bal > best:
            best_t, best = float(t), float(bal)
    return best_t


def summary(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = s >= t
    return {"n": int(len(y)), "auc": auc(y, s), "acc": float((pred == y).mean()),
            "match_ok": float((~pred[y == 0]).mean()), "mismatch_ok": float(pred[y == 1].mean())}


def main() -> int:
    started = time.time()
    model = match_clip.LazyImageModel("auto")
    encode = match_clip.load_text_encoder("auto")
    out_rows, results = [], {}
    threshold = None
    for name in ("unified_val", "unified_test"):
        rows = read(name)
        print(f"[{name}] {len(rows)}문항", flush=True)
        cos = cosine(rows, name, model, encode)
        score = 1.0 - cos
        types = np.array([r["type"] for r in rows])
        keep = np.isin(types, ["TT", "TT_x"])
        y = (types[keep] == "TT_x").astype(int)
        if threshold is None:
            threshold = pick_threshold(y, score[keep])
            print(f"  기준값 (val에서 결정): mismatch_score >= {threshold:.4f}", flush=True)
        results[name] = summary(y, score[keep], threshold)
        results[name]["by_type"] = {t: float((score[types == t] >= threshold).mean()) for t in ["TT", "TT_x", "TF", "FT", "FF"]}
        for r, c, s in zip(rows, cos, score):
            out_rows.append({"set": name, "item_id": r["item_id"], "type": r["type"], "cosine": f"{c:.5f}",
                             "mismatch_score": f"{s:.5f}", "pred_mismatch": int(s >= threshold)})

    with open(HERE / "scores_clip_context.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out_rows[0]))
        w.writeheader(); w.writerows(out_rows)
    (HERE / "threshold_clip_context.json").write_text(json.dumps(
        {"threshold_mismatch_score": threshold, "picked_on": "unified_val TT vs TT_x, max balanced accuracy"},
        indent=2), encoding="utf-8")

    def pct(x):
        return f"{x * 100:.1f}%"
    lines = ["# ③ 맥락 판정 (CLIP ViT-L/14 유사도, 학습 없음)", "",
             f"기준값: mismatch_score(= 1 - 코사인 유사도) ≥ {threshold:.4f} 이면 \"다른 사건\" (unified_val에서 한 번 정함)", "",
             "| 세트 | 문항 (TT + TT_x) | AUC | 정확도 | 같은 사건을 맞다고 (TT) | 다른 사건을 안 맞다고 (TT_x) |",
             "|---|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['n']:,} | {m['auc']:.3f} | {pct(m['acc'])} | {pct(m['match_ok'])} | {pct(m['mismatch_ok'])} |")
    lines += ["", "**종류별로 \"다른 사건\"이라고 판정한 비율** (TT_x만 높아야 정상)", "",
              "| 세트 | TT | TT_x | TF | FT | FF |", "|---|---|---|---|---|---|"]
    for name, m in results.items():
        b = m["by_type"]
        lines.append(f"| {name} | " + " | ".join(pct(b[t]) for t in ["TT", "TT_x", "TF", "FT", "FF"]) + " |")
    lines += ["", f"사진은 원본(image_path), 계산은 CPU, 걸린 시간 {(time.time() - started) / 60:.0f}분."]
    (HERE / "metrics_clip_context.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
