#!/usr/bin/env python3
"""UnivFD(CLIP ViT-L/14) 이미지 특징을 한 번 뽑아 .npy(fp16)로 캐싱한다.

UnivFD 공식 테스트 전처리 그대로: CenterCrop(224) (크기 변경 없음) → ToTensor → CLIP mean/std.
UnivFD 모델 = CLIP encode_image(768차원) + 선형 헤드이므로, 특징만 저장해 두면
공개 헤드 평가와 헤드 재학습을 모두 이 캐시로 할 수 있다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/univfd/extract_features.py --univfd ../UniversalFakeDetect

결과 (data/ 아래라 깃에 올라가지 않음):
    data/ai_photos/features/univfd_{raw,norm}.npy      (N, 768) float16
    data/ai_photos/features/univfd_{raw,norm}_ids.txt  image_id (행 순서)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
TRANSFORM = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
PATH_COL = {"raw": "image_path", "norm": "normalized_path"}


class Photos(Dataset):
    def __init__(self, root: Path, paths: list[str]):
        self.root, self.paths = root, paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            return TRANSFORM(im.convert("RGB"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--univfd", required=True, help="UniversalFakeDetect 공식 코드 폴더")
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--variants", nargs="+", default=["raw", "norm"], choices=list(PATH_COL))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.univfd).resolve()))
    from models.clip import clip  # 공식 코드에 들어 있는 CLIP

    data = Path(args.data)
    out = data / "features"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(data / "ai_photos.csv")

    model, _ = clip.load("ViT-L/14", device="cpu")  # 공식 코드처럼 fp32로 불러옴
    model = model.float().cuda().eval()

    for variant in args.variants:
        rows = table[table[PATH_COL[variant]].notna()]
        loader = DataLoader(Photos(data, rows[PATH_COL[variant]].tolist()), batch_size=args.batch,
                            num_workers=args.workers, pin_memory=True)
        feats, started = [], time.time()
        with torch.no_grad():
            for k, x in enumerate(loader):
                feats.append(model.encode_image(x.cuda(non_blocking=True)).float().cpu())
                if k % 20 == 0:
                    print(f"{variant}: {k * args.batch}/{len(rows)}", flush=True)
        feats = torch.cat(feats).numpy().astype(np.float16)
        np.save(out / f"univfd_{variant}.npy", feats)
        (out / f"univfd_{variant}_ids.txt").write_text("\n".join(rows["image_id"]) + "\n", encoding="utf-8")
        print(f"{variant}: {feats.shape} 저장 ({time.time() - started:.0f}초)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
