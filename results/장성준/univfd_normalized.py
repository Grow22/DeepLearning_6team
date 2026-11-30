#!/usr/bin/env python3
"""정규화 사진으로 UnivFD 방식 AI 사진 판정 (팀 공통 평가 기준).

팀원(Qwen 실험)과 같은 기준으로 비교하려고, 원본 사진 대신 데이터 준비에서 만든 정규화 사진
(가운데 256×256 자르기 + 같은 품질 JPEG)으로 학습·검증·시험을 한다. 진짜·AI 사진의 크기·형식 차이가
판정에 끼어들지 않게 하려는 것이다.
    학습         정규화 train 8,958장 (진짜·AI 4,479장씩)
    설정 고르기  정규화 validation 2,344장: C는 AUC로, 기준값은 정확도로 (같으면 0.5에 가까운 값)
    시험         정규화 test 2,500장 (분할마다 500장)
특징은 univfd.py와 같은 CLIP ViT-L/14 이미지 특징이다.

실행 (저장소 맨 위 폴더에서, prepare_all.py를 먼저 실행한 뒤):
    python results/장성준/univfd_normalized.py          # CPU 2코어로 약 40분
결과 (data/ 폴더는 깃에 올라가지 않는다):
    data/univfd_norm/features/  특징 (중간에 멈춰도 다시 실행하면 이어서 계산)
    data/univfd_norm/scores.csv 시험 사진마다 AI일 확률 (image_id, split, score)
    data/univfd_norm/head.json  고른 C와 기준값, validation 성능
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
import univfd  # noqa: E402

THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def pick_threshold(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """validation 정확도가 가장 높은 기준값 (0.01 간격). 같으면 0.5에 가장 가까운 값. → (기준값, 정확도)"""
    accs = np.array([((prob >= t) == y).mean() for t in THRESHOLDS])
    best = np.flatnonzero(accs == accs.max())
    k = best[np.argmin(np.abs(THRESHOLDS[best] - 0.5))]
    return float(THRESHOLDS[k]), float(accs[k])


def main(argv: list[str] | None = None, model=None) -> int:
    parser = argparse.ArgumentParser(description="정규화 사진으로 UnivFD 방식 AI 사진 판정 (CLIP ViT-L/14 + 로지스틱 회귀)")
    parser.add_argument("--data", default=str(REPO_ROOT / "data"), help="prepare_all.py로 받은 data 폴더")
    parser.add_argument("--out", default=None, help="결과 폴더 (기본: data/univfd_norm)")
    parser.add_argument("--backend", default="auto", choices=["auto", "openvino", "onnxruntime"])
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "univfd_norm"
    photos_csv = data / "ai_photos" / "ai_photos.csv"
    if not photos_csv.exists():
        raise SystemExit("사진이 없어요. 먼저 python data_preparation/prepare_all.py 를 실행해 주세요.")
    photos = defaultdict(list)
    with open(photos_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["normalized_path"]:  # 정규화 사진이 있는 것만 (팀원 실험과 같은 표본)
                photos[r["split"]].append(r)
    splits = ["train", "validation", *univfd.TEST_SPLITS]
    for split in splits:
        if not photos[split]:
            raise SystemExit(f"{split} 정규화 사진이 없어요. python data_preparation/prepare_all.py 를 실행해 주세요.")

    started = time.time()
    model = model or univfd.load_model(args.backend)
    print("[1/3] 특징 계산 (CLIP ViT-L/14, 정규화 사진)", flush=True)
    feats = {}
    for split in splits:
        rows = photos[split]
        feats[split] = univfd.embed(f"norm-{split}", [r["image_id"] for r in rows],
                                    lambda k, rows=rows: univfd.open_rgb(data / "ai_photos" / rows[k]["normalized_path"]),
                                    model, out / "features", args.batch)
    y = {s: np.array([int(r["label"]) for r in photos[s]]) for s in splits}

    print("[2/3] 선형 분류기 학습, 기준값 고르기", flush=True)
    head = univfd.fit_head(univfd.l2(feats["train"]), y["train"], univfd.l2(feats["validation"]), y["validation"])
    val_prob = head["model"].predict_proba(univfd.l2(feats["validation"]))[:, 1]
    threshold, val_acc_t = pick_threshold(y["validation"], val_prob)
    print(f"  고른 설정: C={head['C']} (validation AUC {head['val_auc']:.4f}), "
          f"기준값 {threshold} (validation 정확도 {val_acc_t:.4f}, 0.5일 때 {head['val_acc']:.4f})", flush=True)

    print("[3/3] 시험 점수 내기", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "split", "score"])
        for split in univfd.TEST_SPLITS:
            prob = head["model"].predict_proba(univfd.l2(feats[split]))[:, 1]
            writer.writerows([r["image_id"], split, f"{p:.6f}"] for r, p in zip(photos[split], prob))
    info = {"model": univfd.MODEL_REPO, "photos": "normalized", "C": head["C"], "val_auc": head["val_auc"],
            "val_acc_at_0.5": head["val_acc"], "threshold": threshold, "val_acc_at_threshold": val_acc_t,
            "train": len(y["train"]), "validation": len(y["validation"]),
            "test": sum(len(photos[s]) for s in univfd.TEST_SPLITS)}
    (out / "head.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "head.pkl").write_bytes(pickle.dumps(head["model"]))
    print(f"완료 ({(time.time() - started) / 60:.1f}분) → {out / 'scores.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
