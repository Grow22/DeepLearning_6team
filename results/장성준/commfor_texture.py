#!/usr/bin/env python3
"""Exp 5: 1단계 사진 판별에서 가운데 256×256 대신 '무늬가 가장 많은' 256×256 조각을 CommFor 384로 본다.

왜: Exp 4(가운데 자르기)는 가운데가 밋밋한 사진(바닥·하늘·벽)이면 진짜 사진도 AI로 판정하는 경우가 많았다.
    Exp 4 시험 사진의 가운데 조각을 무늬 양으로 5등분하면 가장 밋밋한 20%는 진짜 사진의 69%를 AI로 봤고,
    가장 세밀한 20%는 21%였다. 큰 사진은 가운데 256×256이 사진의 6%뿐이라 밋밋한 곳만 볼 때가 많다.
    합성 사진 판별 연구(TextureCrop, Konstantinidou et al. 2024)도 세부가 많은 조각을 골라 보면 낫다고 보고했다.
바뀌는 것은 조각 위치뿐이고 나머지는 Exp 4와 같다 (Ablation: Exp 4 → 5):
    - 크기 256×256, 줄이거나 늘리지 않음, JPEG 품질 95로 다시 저장 (prepare_ai_photos.normalize_image와 바이트까지 같은 방식)
    - 조각은 사진 가운데 60% 안에서만 고른다 (가로·세로 각각 양쪽 20%는 뺀다). 가장자리의 로고·글자를 고르지 않으려는 것으로,
      BBC 진짜 사진의 로고(왼쪽 아래, 높이 86% 아래)는 이 범위 밖이다. 가운데 60%가 256보다 좁은 축은 Exp 4처럼 가운데에 둔다.
    - 무늬 양 = 흑백으로 바꾼 사진의 라플라시안 절댓값 평균. 16px 간격으로 옮겨 가며(가운데 자리도 후보) 가장 큰 곳을 고르고,
      같으면 가운데에 가까운 곳. 그래서 단색처럼 무늬가 없는 사진은 Exp 4와 똑같은 조각이 된다.
    - 기준값은 Exp 4와 같은 방법(commfor_norm.best_threshold)으로 validation 2,344장에서만 고른다. 시험 세트는 마지막 평가에만 쓴다.
    - 위 설정(60%, 16px, 라플라시안)은 시험 점수를 보기 전에 정했고, 결과를 보고 바꾸지 않는다.
점수: CommFor 384를 numpy로 계산한다 (commfor_numpy.py, 시연 프로그램과 같은 코드). 시작할 때 validation 가운데 조각
      (Exp 4가 쓴 정규화 사진)으로 Exp 4 점수(Colab GPU)와 같은 값이 나오는지 먼저 확인하고, 다르면 멈춘다.

실행 (저장소 맨 위 폴더에서):
    python results/장성준/commfor_texture.py score       # validation 2,344 + 시험 2,500장 (CPU 1코어 약 1시간, 멈춰도 이어서 함)
    # 코어가 여럿이면 나눠서 동시에: ... score --part 0/2 & ... score --part 1/2  (같은 파일에 겹치지 않게 모인다)
    python results/장성준/commfor_texture.py threshold   # 기준값 고르기 → data/commfor/preds_commfor384_texture.csv
결과:
    results/장성준/commfor384_texture_scores.csv          사진마다 고른 조각 위치(left, top), 무늬 양, 점수
    results/장성준/commfor384_texture_scores_parity.json  Exp 4 점수와 같은 값이 나오는지 확인한 결과
    results/장성준/commfor_texture_threshold.json         기준값, validation·시험 정확도
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "data_preparation" / "ai_photos"))
from prepare_ai_photos import CROP, JPEG_QUALITY  # noqa: E402  (Exp 4 정규화와 같은 크기·품질)

from commfor_norm import TEST_SPLITS, best_threshold, read_csv  # noqa: E402  (Exp 4와 같은 기준값 규칙)

SEARCH = 0.6           # 조각을 고르는 범위: 가로·세로 각각 가운데 60%
STRIDE = 16            # 조각을 옮기는 간격 (px)
PARITY_RTOL = 1e-3     # Exp 4 점수와의 허용 차이 (상대)
PARITY_ATOL = 1e-6     # Exp 4 점수와의 허용 차이 (절대)
FIELDS = ["image_id", "split", "label", "left", "top", "moved", "texture", "center_texture", "score"]


def laplacian(gray: np.ndarray) -> np.ndarray:
    """라플라시안 절댓값 (4방향, 테두리 1px은 0). gray: (h, w)."""
    g = np.asarray(gray, dtype=np.float64)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return lap


def axis_starts(d: int, size: int = CROP, keep: float = SEARCH, stride: int = STRIDE) -> list[int]:
    """한 축에서 조각이 시작할 수 있는 자리. 가운데 keep 비율 안, stride 간격, 가운데 자리와 끝자리 포함."""
    center = (d - size) // 2
    lo = int(round(d * (1 - keep) / 2))
    hi = d - lo - size
    if hi < lo:
        return [center]
    starts = set(range(lo, hi + 1, stride)) | {hi}
    if lo <= center <= hi:
        starts.add(center)
    return sorted(starts)


def search(gray: np.ndarray, size: int = CROP, keep: float = SEARCH, stride: int = STRIDE) -> dict | None:
    """무늬(라플라시안 절댓값 평균)가 가장 큰 조각. 사진이 size보다 작으면 None (Exp 4 정규화와 같음)."""
    h, w = gray.shape
    if min(h, w) < size:
        return None
    lap = laplacian(gray)
    ii = np.zeros((h + 1, w + 1))
    ii[1:, 1:] = lap.cumsum(0).cumsum(1)
    ys = np.array(axis_starts(h, size, keep, stride))[:, None]
    xs = np.array(axis_starts(w, size, keep, stride))[None, :]
    sums = ii[ys + size, xs + size] - ii[ys, xs + size] - ii[ys + size, xs] + ii[ys, xs]
    cy, cx = (h - size) // 2, (w - size) // 2
    best = sums.max()
    tied = np.argwhere(sums >= best - 1e-9 * max(1.0, abs(best)))
    dist = [(int(ys[i, 0]) - cy) ** 2 + (int(xs[0, j]) - cx) ** 2 for i, j in tied]
    i, j = tied[int(np.argmin(dist))]
    top, left = int(ys[i, 0]), int(xs[0, j])
    center_sum = ii[cy + size, cx + size] - ii[cy, cx + size] - ii[cy + size, cx] + ii[cy, cx]
    return {"left": left, "top": top, "texture": float(sums[i, j]) / size ** 2,
            "center_texture": float(center_sum) / size ** 2, "moved": int((left, top) != (cx, cy))}


def texture_box(gray: np.ndarray) -> tuple[int, int] | None:
    """고른 조각의 왼쪽 위 (left, top)."""
    found = search(gray)
    return None if found is None else (found["left"], found["top"])


def crop_jpeg(rgb, left: int, top: int) -> bytes:
    """조각을 잘라 Exp 4 정규화와 같은 방식(JPEG 품질 95)으로 저장한 바이트."""
    buf = io.BytesIO()
    rgb.crop((left, top, left + CROP, top + CROP)).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def texture_crop(img) -> tuple[bytes, tuple[int, int]] | None:
    """원본 사진 → (조각 JPEG 바이트, (left, top)). 256px보다 작으면 None."""
    rgb = img.convert("RGB")
    found = search(np.asarray(rgb.convert("L"), dtype=np.float32))
    if found is None:
        return None
    return crop_jpeg(rgb, found["left"], found["top"]), (found["left"], found["top"])


def parity_check(det, rows: list[dict], data: Path, reference: dict, n: int) -> dict:
    """validation 가운데 조각(Exp 4가 쓴 정규화 사진) n장을 다시 계산해 Exp 4 점수와 같은지 본다."""
    from PIL import Image
    worst = {"abs": 0.0, "rel": 0.0}
    for r in [r for r in rows if r["split"] == "validation"][:n]:
        with Image.open(data / "ai_photos" / r["normalized_path"]) as im:
            s = det.score_normalized(im.convert("RGB"))
        ref = reference[r["image_id"]]
        diff = abs(s - ref)
        worst = {"abs": max(worst["abs"], diff), "rel": max(worst["rel"], diff / max(abs(ref), 1e-12))}
        if diff > PARITY_ATOL + PARITY_RTOL * abs(ref):
            raise SystemExit(f"{r['image_id']}: 다시 계산한 점수 {s:.6g}가 Exp 4 점수 {ref:.6g}와 달라요. "
                             "모델·전처리가 Exp 4와 같은지 확인해 주세요.")
    return {"images": min(n, sum(r["split"] == "validation" for r in rows)), "max_abs_diff": worst["abs"],
            "max_rel_diff": worst["rel"], "rule": f"|차이| ≤ {PARITY_ATOL} + {PARITY_RTOL} × Exp 4 점수"}


def score(data: Path, out: Path, reference_csv: Path, parity: int, det=None, part: str = "0/1") -> int:
    from PIL import Image
    rows = [r for r in read_csv(data / "ai_photos" / "ai_photos.csv")
            if (r["split"] == "validation" or r["split"] in TEST_SPLITS) and r["normalized_path"]]
    k_part, n_part = (int(x) for x in part.split("/"))
    mine = {r["image_id"] for i, r in enumerate(rows) if i % n_part == k_part}
    if det is None:
        from commfor_numpy import CommForDetector
        det = CommForDetector()
    reference = {r["image_id"]: float(r["score"]) for r in read_csv(reference_csv)}
    check = parity_check(det, rows, data, reference, parity)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.stem}_parity.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exp 4 점수와 같은지 확인: {check['images']}장, 최대 상대 차이 {check['max_rel_diff']:.2e}", flush=True)
    done = {r["image_id"] for r in read_csv(out)} if out.exists() and out.stat().st_size else set()
    todo = [r for r in rows if r["image_id"] not in done and r["image_id"] in mine]
    started = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for k, r in enumerate(todo, 1):
            with Image.open(data / "ai_photos" / r["image_path"]) as im:
                rgb = im.convert("RGB")
            found = search(np.asarray(rgb.convert("L"), dtype=np.float32))
            with Image.open(io.BytesIO(crop_jpeg(rgb, found["left"], found["top"]))) as crop:
                s = det.score_normalized(crop.convert("RGB"))
            writer.writerow({"image_id": r["image_id"], "split": r["split"], "label": r["label"],
                             "left": found["left"], "top": found["top"], "moved": found["moved"],
                             "texture": f"{found['texture']:.4f}", "center_texture": f"{found['center_texture']:.4f}",
                             "score": f"{s:.12g}"})
            f.flush()
            if k % 100 == 0 or k == len(todo):
                rate = (time.time() - started) / k
                print(f"  [{part}] {k:,}/{len(todo):,}장 · 남은 시간 약 {rate * (len(todo) - k) / 60:.0f}분", flush=True)
    print(f"완료 → {out}", flush=True)
    return 0


def threshold(scores_csv: Path, preds_csv: Path, info_json: Path) -> int:
    rows = read_csv(scores_csv)
    val = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] in TEST_SPLITS]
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
    parity_json = scores_csv.parent / f"{scores_csv.stem}_parity.json"
    info = {"model": "OwensLab/commfor-model-384 (numpy, commfor_numpy.py)",
            "photos": f"무늬가 가장 많은 {CROP}×{CROP} 조각 (가운데 {SEARCH:.0%} 안, {STRIDE}px 간격, 라플라시안), JPEG {JPEG_QUALITY}",
            "threshold": t,
            "threshold_rule": "validation 정확도 최대, 점수 ≥ 기준값이면 AI (Exp 4·YuMin best_threshold와 같음)",
            "val_accuracy": val_acc, "val_images": len(val), "test_images": len(test), "test_accuracy": test_acc,
            "val_moved_share": float(np.mean([r["moved"] == "1" for r in val])) if val else None,
            "test_moved_share": float(np.mean([r["moved"] == "1" for r in test])) if test else None,
            "parity_with_exp4": json.loads(parity_json.read_text(encoding="utf-8")) if parity_json.exists() else None}
    info_json.parent.mkdir(parents=True, exist_ok=True)
    info_json.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"기준값 {t:.6g} (validation 정확도 {val_acc:.4f}, {len(val):,}장) · 시험 정확도 {test_acc:.4f} → {preds_csv}")
    return 0


def main(argv: list[str] | None = None, detector=None) -> int:
    parser = argparse.ArgumentParser(description="Exp 5: 무늬가 가장 많은 조각으로 CommFor 판정")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="validation·시험 사진마다 조각을 고르고 CommFor 점수 내기")
    s.add_argument("--data", default=str(REPO_ROOT / "data"))
    s.add_argument("--out", default=str(HERE / "commfor384_texture_scores.csv"))
    s.add_argument("--reference", default=str(HERE / "commfor384_norm_scores.csv"),
                   help="Exp 4 점수 (Colab 노트북 결과, 같은 모델인지 확인용)")
    s.add_argument("--parity", type=int, default=20, help="Exp 4 점수와 비교할 validation 사진 수")
    s.add_argument("--part", default="0/1", help="K/N: N개로 나눈 것 중 K번째만 (코어마다 하나씩 동시에 돌릴 때)")
    t = sub.add_parser("threshold", help="validation에서 기준값 고르고 시험 판정 쓰기")
    t.add_argument("--scores", default=str(HERE / "commfor384_texture_scores.csv"))
    t.add_argument("--preds", default=str(REPO_ROOT / "data" / "commfor" / "preds_commfor384_texture.csv"))
    t.add_argument("--info", default=str(HERE / "commfor_texture_threshold.json"))
    args = parser.parse_args(argv)
    if args.cmd == "score":
        return score(Path(args.data), Path(args.out), Path(args.reference), args.parity, detector, args.part)
    return threshold(Path(args.scores), Path(args.preds), Path(args.info))


if __name__ == "__main__":
    sys.exit(main())
