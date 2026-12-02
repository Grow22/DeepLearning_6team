#!/usr/bin/env python3
"""캐싱한 CLIP 특징으로 UnivFD를 평가한다.

방법
  zeroshot  : 공개 가중치(ProGAN 학습 선형 헤드, fc_weights.pth) 그대로. 학습 없음.
  retrained : 같은 CLIP 특징 위에 선형 헤드를 MiRAGeNews train(원본 사진)으로 다시 학습.
              Adam lr 1e-3, batch 64, 10 epochs, BCE.

임계값
  zeroshot  : 0.5 (공식 기본값). 참고용으로 validation에서 정한 값도 같이 보고.
  retrained : 편집하지 않은(원본) validation에서 정확도가 가장 높은 값 하나를 정해 모든 test에 그대로 적용.
정답(label)은 학습(train), 임계값 정하기(validation), 채점(test)에만 쓴다.

실행 (저장소 맨 위 폴더에서, extract_features.py 다음에):
    python results/yumin/univfd/evaluate.py --univfd ../UniversalFakeDetect
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TESTS = ["test1_nyt_mj", "test2_bbc_dalle", "test3_cnn_dalle", "test4_bbc_sdxl", "test5_cnn_sdxl"]
SEED = 0


def load_feats(feat_dir: Path, variant: str) -> pd.DataFrame:
    x = np.load(feat_dir / f"univfd_{variant}.npy").astype(np.float32)
    ids = (feat_dir / f"univfd_{variant}_ids.txt").read_text(encoding="utf-8").split()
    assert len(ids) == len(x)
    return pd.DataFrame({"image_id": ids, "feat": list(x)})


def apply_head(x: np.ndarray, w: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(torch.from_numpy(x) @ w.T + b).squeeze(1).numpy()


def train_head(x: np.ndarray, y: np.ndarray, epochs=10, lr=1e-3, batch=64):
    torch.manual_seed(SEED)
    head = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(epochs):
        perm, total = torch.randperm(len(xt), generator=gen), 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(head(xt[idx]).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {epoch + 1:2d} loss {total / len(xt):.4f}")
    return head.weight.detach(), head.bias.detach()


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """정확도(score >= t → AI)가 가장 높은 t. 공식 find_best_threshold와 같은 방식."""
    cands = np.unique(s)
    accs = [((s >= t).astype(int) == y).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


def metrics(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = (s >= t).astype(int)
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, s)), "acc": float((pred == y).mean()),
            "fpr": float(pred[y == 0].mean()), "tpr": float(pred[y == 1].mean())}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--univfd", required=True, help="UniversalFakeDetect 공식 코드 폴더 (fc_weights.pth)")
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    table = pd.read_csv(data / "ai_photos.csv")[["image_id", "split", "label"]]
    feats = {v: load_feats(data / "features", v).merge(table, on="image_id") for v in ("raw", "norm")}

    sd = torch.load(Path(args.univfd) / "pretrained_weights" / "fc_weights.pth", map_location="cpu")
    heads = {"zeroshot": (sd["weight"].float(), sd["bias"].float())}

    train = feats["raw"][feats["raw"]["split"] == "train"]
    print(f"헤드 재학습: train 원본 사진 {len(train)}장")
    heads["retrained"] = train_head(np.stack(train["feat"]), train["label"].to_numpy())

    results, thresholds = [], {}
    for method, (w, b) in heads.items():
        scored = {v: df.assign(score=apply_head(np.stack(df["feat"]), w, b)) for v, df in feats.items()}
        val = scored["raw"][scored["raw"]["split"] == "validation"]
        t_val = best_threshold(val["label"].to_numpy(), val["score"].to_numpy())
        rules = {"0.5": 0.5, "val": t_val} if method == "zeroshot" else {"val": t_val}
        for rule, t in rules.items():
            thresholds[f"{method}@{rule}"] = t
            for variant, df in scored.items():
                for split in ["validation"] + TESTS:
                    d = df[df["split"] == split]
                    results.append({"method": method, "threshold": rule, "t": t, "variant": variant,
                                    "split": split, **metrics(d["label"].to_numpy(), d["score"].to_numpy(), t)})
                test = df[df["split"].isin(TESTS)]
                (test.assign(pred=(test["score"] >= t).astype(int), score=test["score"].round(6))
                 [["image_id", "pred", "score"]]
                 .to_csv(out / f"preds_{method}_t{rule}_{variant}.csv", index=False))

    res = pd.DataFrame(results)
    res.to_csv(out / "metrics_all.csv", index=False, float_format="%.4f")
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    for (m, r), g in res.groupby(["method", "threshold"], sort=False):
        print(f"\n== {m} (임계값 {r} = {g['t'].iloc[0]:.4f})")
        print(g.pivot_table(index="split", columns="variant", values=["auc", "acc", "fpr", "tpr"],
                            sort=False).round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
