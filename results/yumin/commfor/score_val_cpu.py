#!/usr/bin/env python3
"""Community Forensics 384를 MiRAGeNews validation 사진에 CPU로 돌려 점수만 저장한다.

목적: "진짜 뉴스 오판을 최소로" 원칙으로 M1 기준값을 val에서 다시 정하려고 (choose_thresholds.py가 읽는다).
전처리·모델은 eval_commfor.py와 같다 (짧은 변 440 → 가운데 384, ImageNet 정규화). GPU 대신 CPU만 쓴다.

실행 (저장소 맨 위 폴더에서, Community-Forensics 저장소를 옆 폴더에 받아 둔 상태):
    python results/yumin/commfor/score_val_cpu.py --commfor ../Community-Forensics
결과: results/yumin/commfor/scores_commfor384_validation.csv  (image_id, label, score_norm, score_raw)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--commfor", required=True)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.commfor).resolve()))
    import models

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = models.ViTClassifier.from_pretrained("OwensLab/commfor-model-384", model_size="small", input_size=384,
                                                 patch_size=16, device="cpu").eval()
    tf = transforms.Compose([transforms.Resize(440), transforms.CenterCrop(384), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    data = REPO_ROOT / "data" / "ai_photos"
    with open(data / "ai_photos.csv", newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation" and r["normalized_path"]]
    print(f"validation 사진 {len(rows)}장 (형식 맞춘 사진이 있는 것)", flush=True)

    out = {r["image_id"]: {"image_id": r["image_id"], "label": r["label"]} for r in rows}
    for col, key in (("normalized_path", "score_norm"), ("image_path", "score_raw")):
        started = time.time()
        with torch.no_grad():
            for b in range(0, len(rows), args.batch):
                chunk = rows[b:b + args.batch]
                x = torch.stack([tf(Image.open(data / r[col]).convert("RGB")) for r in chunk])
                s = torch.sigmoid(model(x)).view(-1).tolist()
                for r, v in zip(chunk, s):
                    out[r["image_id"]][key] = f"{v:.6f}"
                done = b + len(chunk)
                if done % 320 == 0 or done == len(rows):
                    spent = time.time() - started
                    print(f"  {key}: {done}/{len(rows)}장 ({spent / 60:.1f}분, 남은 시간 약 "
                          f"{spent / done * (len(rows) - done) / 60:.0f}분)", flush=True)
    with open(HERE / "scores_commfor384_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image_id", "label", "score_norm", "score_raw"])
        w.writeheader()
        w.writerows(out.values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
