#!/usr/bin/env python3
"""한국 선거 장면 파일럿 사진(진짜 50 + AI 30)으로 Community Forensics 384를 학습 없이 시험한다.

데이터 : image-detection/pilot-data 브랜치의 image_detection/ 폴더
         진짜 = Wikimedia Commons 사진(JPEG 썸네일), AI = Gemini(WEBP) 25장 + ChatGPT(PNG) 5장
조건   : raw  = 받은 파일 그대로
         same = 형식 맞춤. 모든 사진의 아래 8%를 잘라 Gemini 워터마크를 없애고, 짧은 변 512 → JPEG 95
                (진짜는 JPEG, AI는 PNG·WEBP라서 형식 차이로 맞히는 것을 막으려고)
         sns  = same 뒤에 인스타처럼 다시 압축 (짧은 변 512 → JPEG 75)
임계값 : MiRAGeNews에서 정한 값을 그대로 쓴다 (0.5, 원본 validation 0.0067). 이 사진들로 고르지 않는다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/commfor/eval_pilot_korea.py --commfor ../Community-Forensics --pilot ../pilot_data/image_detection
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

HERE = Path(__file__).resolve().parent
THRESHOLDS = {"0.5": 0.5, "validation 0.0067": 0.0067}


def jpeg(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def short_side(im: Image.Image, n: int) -> Image.Image:
    w, h = im.size
    s = n / min(w, h)
    return im.resize((round(w * s), round(h * s)), Image.BICUBIC)


def variant(im: Image.Image, name: str) -> Image.Image:
    if name == "raw":
        return im
    w, h = im.size
    im = jpeg(short_side(im.crop((0, 0, w, int(h * 0.92))), 512), 95)
    return im if name == "same" else jpeg(im, 75)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--commfor", required=True)
    p.add_argument("--pilot", required=True, help="pilot-data 브랜치의 image_detection 폴더")
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.commfor).resolve()))
    import models

    root = Path(args.pilot)
    meta = pd.read_csv(root / "data" / "meta.csv", encoding="utf-8-sig")
    meta["y"] = (meta.label == "ai").astype(int)
    model = models.ViTClassifier.from_pretrained("OwensLab/commfor-model-384", model_size="small", input_size=384,
                                                 patch_size=16, device="cpu").cuda().eval()
    tf = transforms.Compose([transforms.Resize(440), transforms.CenterCrop(384), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rows, table = [], []
    for name in ["raw", "same", "sns"]:
        with torch.no_grad():
            s = [torch.sigmoid(model(tf(variant(Image.open(root / f).convert("RGB"), name))[None].cuda())).item()
                 for f in meta.file]
        meta[f"score_{name}"] = s
        for tname, t in THRESHOLDS.items():
            for group, d in [("전체", meta), ("Gemini", meta[(meta.y == 0) | (meta.generator == "gemini")]),
                             ("ChatGPT", meta[(meta.y == 0) | (meta.generator == "chatgpt")])]:
                sc, y = d[f"score_{name}"].to_numpy(), d.y.to_numpy()
                pred = (sc >= t).astype(int)
                table.append({"조건": name, "임계값": tname, "AI 생성기": group, "AUC": roc_auc_score(y, sc),
                              "정확도": (pred == y).mean(), "진짜→AI 오판": pred[y == 0].mean(),
                              "AI 잡음": pred[y == 1].mean(), "진짜": int((y == 0).sum()), "AI": int(y.sum())})
    res = pd.DataFrame(table)
    res.to_csv(HERE / "metrics_pilot_korea.csv", index=False, float_format="%.4f")
    meta[["img_id", "label", "generator", "category"] + [c for c in meta if c.startswith("score_")]].to_csv(
        HERE / "scores_pilot_korea.csv", index=False, float_format="%.6f")
    print(res.round(3).to_string(index=False))
    print("\n카테고리별 평균 점수 (same 조건)")
    print(meta.groupby(["label", "category"]).score_same.agg(["mean", "min", "max"]).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
