#!/usr/bin/env python3
"""Community Forensics(CVPR 2025) 공개 가중치를 학습 없이(zero-shot) 우리 test에 돌린다.

모델   : OwensLab/commfor-model-224 또는 -384 (ViT-S, 출력 1개 → sigmoid = AI일 확률)
전처리 : 공식 test 설정 그대로. 짧은 변 256(384는 440)으로 줄이고 가운데 224(384) 자르기,
         ImageNet 평균·표준편차 정규화
사진   : raw(원본) / norm(형식 맞춘 사진) / sns(짧은 변 512 + JPEG 75, 메모리에서만 만듦)
임계값 : (1) 0.5 그대로  (2) 원본 validation에서 정확도 최대인 값 하나를 모든 test에 그대로 적용

실행 (저장소 맨 위 폴더에서):
    python results/yumin/commfor/eval_commfor.py --commfor ../Community-Forensics --size 224
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "univfd"))
from evaluate import REPO_ROOT, TESTS, best_threshold, metrics  # noqa: E402
from extract_aug_features import sns  # noqa: E402

SIZES = {224: 256, 384: 440}  # crop: resize (공식 dataloader.determine_resize_crop_sizes)


class Photos(Dataset):
    def __init__(self, root: Path, items: list[tuple[str, str]], variant: str, tf):
        self.root, self.items, self.variant, self.tf = root, items, variant, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.root / self.items[i][1]) as im:
            im = im.convert("RGB")
        if self.variant == "sns":
            im = sns(im)
        return self.tf(im)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--commfor", required=True, help="Community-Forensics 저장소 폴더 (models.py)")
    p.add_argument("--size", type=int, default=224, choices=[224, 384])
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.commfor).resolve()))
    import models

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"commfor{args.size}"
    model = models.ViTClassifier.from_pretrained(
        f"OwensLab/commfor-model-{args.size}", model_size="small", input_size=args.size,
        patch_size=16, device="cpu").cuda().eval()
    tf = transforms.Compose([
        transforms.Resize(SIZES[args.size]), transforms.CenterCrop(args.size), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    table = pd.read_csv(data / "ai_photos.csv")
    table = table[table["split"].isin(["validation"] + TESTS)]
    scored = {}
    for variant, col in [("raw", "image_path"), ("norm", "normalized_path"), ("sns", "image_path")]:
        rows = table.dropna(subset=[col])
        loader = DataLoader(Photos(data, list(zip(rows["image_id"], rows[col])), variant, tf),
                            batch_size=args.batch, num_workers=args.workers, pin_memory=True)
        scores, started = [], time.time()
        with torch.no_grad():
            for x in loader:
                scores.append(torch.sigmoid(model(x.cuda(non_blocking=True))).float().cpu().view(-1))
        scored[variant] = rows[["image_id", "split", "label"]].assign(score=torch.cat(scores).numpy())
        print(f"{variant}: {len(rows)}장 ({time.time() - started:.0f}초)", flush=True)

    val = scored["raw"][scored["raw"]["split"] == "validation"]
    thresholds = {"fixed0.5": 0.5, "tval": best_threshold(val["label"].to_numpy(), val["score"].to_numpy())}
    results = []
    for tname, t in thresholds.items():
        for variant, df in scored.items():
            for split in ["validation"] + TESTS:
                d = df[df["split"] == split]
                results.append({"method": tag, "threshold": tname, "t": t, "variant": variant, "split": split,
                                **metrics(d["label"].to_numpy(), d["score"].to_numpy(), t)})
            test = df[df["split"].isin(TESTS)]
            (test.assign(pred=(test["score"] >= t).astype(int), score=test["score"].round(6))
             [["image_id", "pred", "score"]].to_csv(out / f"preds_{tag}_{tname}_{variant}.csv", index=False))

    res = pd.DataFrame(results)
    res.to_csv(out / f"metrics_{tag}.csv", index=False, float_format="%.4f")
    (out / f"thresholds_{tag}.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    for tname, g in res.groupby("threshold", sort=False):
        print(f"\n== {tag}, 임계값 {tname} ({g['t'].iloc[0]:.4f})")
        print(g.pivot_table(index="split", columns="variant", values=["auc", "acc", "fpr", "tpr"],
                            sort=False).round(3))
    avg = res[res.split.isin(TESTS)].groupby(["threshold", "variant"], sort=False)[["auc", "acc", "fpr", "tpr"]].mean()
    print("\n== test 평균\n", avg.round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
