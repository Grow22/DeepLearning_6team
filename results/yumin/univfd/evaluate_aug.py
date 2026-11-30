#!/usr/bin/env python3
"""압축·크기 무작위 보강으로 다시 학습한 UnivFD 헤드를 평가하고, 세 방법을 SNS 조건까지 비교한다.

방법
  zeroshot   : 공개 가중치, 임계값 0.5
  retrained  : 원본 train으로 학습한 헤드 (evaluate.py와 같음), 원본 validation 임계값
  augmented  : 보강 train(사진마다 무작위 사본 K장)으로 학습한 헤드, 원본 validation 임계값
               Adam lr 1e-3, batch 64, 10 epochs, BCE, seed 0

평가 사진 종류
  raw  : 원본 / norm : 형식 맞춘 사진(가운데 256 + JPEG 95) / sns : 짧은 변 512 + JPEG 75

실행 (저장소 맨 위 폴더에서, extract_features.py·extract_aug_features.py 다음에):
    python results/yumin/univfd/evaluate_aug.py --univfd ../UniversalFakeDetect
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import REPO_ROOT, TESTS, apply_head, best_threshold, load_feats, metrics, train_head  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTS = ["raw", "norm", "sns"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--univfd", required=True)
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    table = pd.read_csv(data / "ai_photos.csv")[["image_id", "split", "label"]]
    feats = {v: load_feats(data / "features", v).merge(table, on="image_id") for v in VARIANTS}
    aug = load_feats(data / "features", "train_aug").merge(table, on="image_id")

    sd = torch.load(Path(args.univfd) / "pretrained_weights" / "fc_weights.pth", map_location="cpu")
    heads = {"zeroshot": (sd["weight"].float(), sd["bias"].float())}
    train = feats["raw"][feats["raw"]["split"] == "train"]
    print(f"retrained: 원본 train {len(train)}장")
    heads["retrained"] = train_head(np.stack(train["feat"]), train["label"].to_numpy())
    print(f"augmented: 보강 train {len(aug)}장 (사본 포함)")
    heads["augmented"] = train_head(np.stack(aug["feat"]), aug["label"].to_numpy())

    results, thresholds = [], {}
    for method, (w, b) in heads.items():
        scored = {v: df.assign(score=apply_head(np.stack(df["feat"]), w, b)) for v, df in feats.items()}
        val = scored["raw"][scored["raw"]["split"] == "validation"]
        t = 0.5 if method == "zeroshot" else best_threshold(val["label"].to_numpy(), val["score"].to_numpy())
        thresholds[method] = t
        for variant, df in scored.items():
            for split in ["validation"] + TESTS:
                d = df[df["split"] == split]
                results.append({"method": method, "t": t, "variant": variant, "split": split,
                                **metrics(d["label"].to_numpy(), d["score"].to_numpy(), t)})
            if method == "augmented":
                test = df[df["split"].isin(TESTS)]
                (test.assign(pred=(test["score"] >= t).astype(int), score=test["score"].round(6))
                 [["image_id", "pred", "score"]].to_csv(out / f"preds_augmented_{variant}.csv", index=False))

    res = pd.DataFrame(results)
    res.to_csv(out / "metrics_aug_compare.csv", index=False, float_format="%.4f")
    (out / "thresholds_aug.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    for m, g in res.groupby("method", sort=False):
        print(f"\n== {m} (임계값 {g['t'].iloc[0]:.4f})")
        print(g.pivot_table(index="split", columns="variant", values=["auc", "acc", "fpr", "tpr"],
                            sort=False).round(3))
    avg = res[res.split.isin(TESTS)].groupby(["method", "variant"], sort=False)[["auc", "acc", "fpr", "tpr"]].mean()
    print("\n== test 평균\n", avg.round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
