#!/usr/bin/env python3
"""저장 방식(압축 품질·크기·형식)이 힌트가 되지 않도록 보강한 사진의 CLIP 특징을 캐싱한다.

train_aug : train 사진마다 무작위 보강 사본 K장 (진짜·AI 똑같이 적용)
              1) 50% 확률로 0.5~1.0배 축소 (짧은 변이 224 밑으로는 안 줄임)
              2) 10% 확률로 가우시안 블러 (sigma 0.1~1.0)
              3) 항상 JPEG로 다시 저장 (품질 30~95 무작위) → 원래 압축 품질·PNG 여부를 덮음
sns       : SNS에 올라간 상황 흉내. validation·test 사진 전부 같은 조건으로
              짧은 변을 512로 줄이고(더 작으면 그대로) JPEG 품질 75로 다시 저장

보강 값은 image_id와 사본 번호로 정해지는 시드를 써서 다시 돌려도 같다.
전처리(가운데 224 자르기 + CLIP 정규화)는 extract_features.py와 같다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/univfd/extract_aug_features.py --univfd ../UniversalFakeDetect
"""
from __future__ import annotations

import argparse
import hashlib
import io
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import REPO_ROOT, TRANSFORM  # noqa: E402

TESTS = ["test1_nyt_mj", "test2_bbc_dalle", "test3_cnn_dalle", "test4_bbc_sdxl", "test5_cnn_sdxl"]


def jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def train_aug(im: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.5:
        w, h = im.size
        s = max(rng.uniform(0.5, 1.0), min(1.0, 224 / min(w, h)))
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    if rng.random() < 0.1:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 1.0)))
    return jpeg(im, rng.randint(30, 95))


def sns(im: Image.Image) -> Image.Image:
    w, h = im.size
    if min(w, h) > 512:
        s = 512 / min(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return jpeg(im, 75)


class Photos(Dataset):
    def __init__(self, root: Path, items: list[tuple[str, str, int]], mode: str):
        self.root, self.items, self.mode = root, items, mode

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, path, copy = self.items[i]
        with Image.open(self.root / path) as im:
            im = im.convert("RGB")
        if self.mode == "train_aug":
            seed = int(hashlib.md5(f"{image_id}/{copy}".encode()).hexdigest()[:8], 16)
            im = train_aug(im, random.Random(seed))
        else:
            im = sns(im)
        return TRANSFORM(im)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--univfd", required=True)
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--copies", type=int, default=3, help="train 사진마다 보강 사본 수")
    p.add_argument("--modes", nargs="+", default=["sns", "train_aug"], choices=["sns", "train_aug"])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.univfd).resolve()))
    from models.clip import clip

    data = Path(args.data)
    out = data / "features"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(data / "ai_photos.csv")
    model, _ = clip.load("ViT-L/14", device="cpu")
    model = model.float().cuda().eval()

    for mode in args.modes:
        if mode == "train_aug":
            rows = table[table["split"] == "train"]
            items = [(r.image_id, r.image_path, k) for k in range(args.copies) for r in rows.itertuples()]
        else:
            rows = table[table["split"].isin(["validation"] + TESTS)]
            items = [(r.image_id, r.image_path, 0) for r in rows.itertuples()]
        loader = DataLoader(Photos(data, items, mode), batch_size=args.batch,
                            num_workers=args.workers, pin_memory=True)
        feats, started = [], time.time()
        with torch.no_grad():
            for k, x in enumerate(loader):
                feats.append(model.encode_image(x.cuda(non_blocking=True)).float().cpu())
                if k % 20 == 0:
                    print(f"{mode}: {k * args.batch}/{len(items)}", flush=True)
        feats = torch.cat(feats).numpy().astype(np.float16)
        np.save(out / f"univfd_{mode}.npy", feats)
        (out / f"univfd_{mode}_ids.txt").write_text("\n".join(i[0] for i in items) + "\n", encoding="utf-8")
        print(f"{mode}: {feats.shape} 저장 ({time.time() - started:.0f}초)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
