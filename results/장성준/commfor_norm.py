#!/usr/bin/env python3
"""CommFor(Community Forensics, YuMin 실험과 같은 모델)를 정규화 사진에 다시 돌리고, 기준값을 정규화 validation에서 고른다.

왜: YuMin 결과의 기준값(0.0067)은 원본 사진 validation에서 고른 값인데, 정규화 사진 시험에 그대로 썼다.
    UnivFD처럼 정규화 validation에서 고르면 Exp 4가 Exp 2와 사진 모델만 다른 비교가 된다.
순서 (저장소 맨 위 폴더에서):
    1. python results/장성준/commfor_norm.py pack
       → data/commfor/commfor_input.zip (정규화 validation 2,344장 + 시험 2,500장, 사진 목록과 sha1)
    2. Colab(GPU)에서 results/장성준/commfor_colab.ipynb 실행 → commfor384_norm_scores.csv
    3. python results/장성준/commfor_norm.py threshold --scores results/장성준/commfor384_norm_scores.csv
       → data/commfor/preds_commfor384_normval_norm.csv (unified_eval.py --commfor 로 넣는다)
       → results/장성준/commfor_norm_threshold.json (기준값, validation 정확도, 팀원 점수와의 차이)
기준값 고르는 법은 YuMin 코드(results/yumin/univfd/evaluate.py의 best_threshold)와 같다:
    후보는 validation 점수 값들, 점수 ≥ 기준값이면 AI, 정확도가 가장 높은 값 (같으면 작은 값).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TEST_SPLITS = ["test1_nyt_mj", "test2_bbc_dalle", "test3_cnn_dalle", "test4_bbc_sdxl", "test5_cnn_sdxl"]
INPUT_FIELDS = ["image_id", "split", "label", "path", "sha1"]
TOLERANCE = 0.01  # 팀원 시험 점수와 이보다 크게 다르면 전처리가 다른 것 (멈춤)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def best_threshold(y, s) -> float:
    """정확도(점수 ≥ t → AI)가 가장 높은 t. 후보는 점수 값들, 같으면 작은 값 (YuMin best_threshold와 같음)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    cands = np.unique(s)
    accs = [((s >= t).astype(int) == y).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


def pack(data: Path, out: Path) -> int:
    """정규화 validation·시험 사진과 목록(images.csv)을 압축 없이 묶는다 (JPEG은 더 줄지 않는다)."""
    rows = [r for r in read_csv(data / "ai_photos" / "ai_photos.csv") if r["normalized_path"]]
    order = ["validation", *TEST_SPLITS]
    rows = sorted((r for r in rows if r["split"] in order), key=lambda r: order.index(r["split"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    listed = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for r in rows:
            blob = (data / "ai_photos" / r["normalized_path"]).read_bytes()
            z.writestr(f"commfor_input/{r['normalized_path']}", blob)
            listed.append({"image_id": r["image_id"], "split": r["split"], "label": r["label"],
                           "path": r["normalized_path"], "sha1": hashlib.sha1(blob).hexdigest()})
        text = [",".join(INPUT_FIELDS)] + [",".join(str(r[k]) for k in INPUT_FIELDS) for r in listed]
        z.writestr("commfor_input/images.csv", "\n".join(text) + "\n")
    counts = {s: sum(r["split"] == s for r in listed) for s in order}
    print(f"사진 {len(listed):,}장 → {out} ({out.stat().st_size / 1e6:.0f}MB) {counts}")
    return 0


def threshold(scores_csv: Path, reference_csv: Path, preds_csv: Path, info_json: Path, tolerance: float) -> int:
    rows = read_csv(scores_csv)
    val = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] in TEST_SPLITS]
    ref = {r["image_id"]: float(r["score"]) for r in read_csv(reference_csv)}
    if {r["image_id"] for r in test} != set(ref):
        raise SystemExit(f"시험 사진이 팀원 결과와 달라요 ({len(test):,}장 vs {len(ref):,}장).")
    diff = max(abs(float(r["score"]) - ref[r["image_id"]]) for r in test)
    if diff > tolerance:
        raise SystemExit(f"시험 점수가 팀원 결과와 너무 달라요 (최대 차이 {diff:.4f}). 전처리·모델이 같은지 확인해 주세요.")
    y_val = [int(r["label"]) for r in val]
    s_val = [float(r["score"]) for r in val]
    t = best_threshold(y_val, s_val)
    val_acc = float(np.mean((np.array(s_val) >= t).astype(int) == np.array(y_val)))
    preds_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(preds_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "pred", "score"])
        writer.writeheader()
        writer.writerows({"image_id": r["image_id"], "pred": int(float(r["score"]) >= t), "score": r["score"]} for r in test)
    test_acc = float(np.mean([int(float(r["score"]) >= t) == int(r["label"]) for r in test]))
    info = {"model": "OwensLab/commfor-model-384", "photos": "normalized", "threshold": t,
            "threshold_rule": "validation(정규화) 정확도 최대, 점수 ≥ 기준값이면 AI (YuMin best_threshold와 같음)",
            "val_accuracy": val_acc, "val_images": len(val), "test_images": len(test), "test_accuracy": test_acc,
            "reference": str(reference_csv.name), "reference_max_abs_diff": diff}
    info_json.parent.mkdir(parents=True, exist_ok=True)
    info_json.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"기준값 {t:.6g} (정규화 validation 정확도 {val_acc:.4f}, {len(val):,}장) · 시험 정확도 {test_acc:.4f} · "
          f"팀원 시험 점수와 최대 차이 {diff:.2e} → {preds_csv}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CommFor를 정규화 사진으로 다시 돌리기 (Colab 입력 묶기, 기준값 고르기)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="Colab에 올릴 사진 묶음 만들기")
    p.add_argument("--data", default=str(REPO_ROOT / "data"))
    p.add_argument("--zip", default=str(REPO_ROOT / "data" / "commfor" / "commfor_input.zip"))
    t = sub.add_parser("threshold", help="Colab 점수로 기준값 고르고 시험 판정 쓰기")
    t.add_argument("--scores", default=str(HERE / "commfor384_norm_scores.csv"), help="Colab 노트북 결과")
    t.add_argument("--reference", default=str(REPO_ROOT / "data" / "commfor" / "preds_commfor384_tval_norm.csv"),
                   help="YuMin 시험 점수 (같은 모델·같은 사진인지 확인용)")
    t.add_argument("--preds", default=str(REPO_ROOT / "data" / "commfor" / "preds_commfor384_normval_norm.csv"))
    t.add_argument("--info", default=str(HERE / "commfor_norm_threshold.json"))
    t.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args(argv)
    if args.cmd == "pack":
        return pack(Path(args.data), Path(args.zip))
    return threshold(Path(args.scores), Path(args.reference), Path(args.preds), Path(args.info), args.tolerance)


if __name__ == "__main__":
    sys.exit(main())
