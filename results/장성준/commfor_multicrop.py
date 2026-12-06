#!/usr/bin/env python3
"""Exp 6: 1단계 사진 판별에서 무늬가 많은 256×256 조각 5개를 CommFor 384로 보고 로짓을 평균낸다.

왜: Exp 5는 무늬가 가장 많은 조각 1개만 봐서, 사진의 다른 곳에 있는 흔적은 보지 못한다.
    합성 사진 판별 연구(TextureCrop, Konstantinidou et al. 2024)는 사진을 칸으로 나눠 무늬가 많은 칸 10개를 고르고
    로짓을 평균냈다 (평균이 최댓값·다수결보다 나았다). 우리 사진은 대부분 작아서 가운데 60% 안에 5개로 정했다.
바뀌는 것은 조각 수뿐이고 나머지는 Exp 5와 같다 (Ablation: Exp 5 → 6):
    - 조각을 고르는 범위(가로·세로 각각 가운데 60%), 16px 간격, 라플라시안 무늬 양, 256×256, JPEG 95는 Exp 5와 같다.
    - 첫 조각은 Exp 5가 고른 조각 그대로다. 점수도 Exp 5 점수를 로짓으로 되돌려 다시 쓴다
      (시작할 때 validation 몇 장은 다시 계산해서 같은 값인지 확인하고, 다르면 멈춘다).
    - 나머지는 무늬가 많은 순서(같으면 가운데에 가까운 순서)로, 이미 고른 조각과 넓이의 절반 넘게 겹치지 않는 것만 고른다.
      그렇게 5개가 안 되면 남은 자리 중 무늬가 많은 순서로 채운다.
    - 모든 사진에서 조각 수를 5개로 같게 한다. 시험 세트 2~5는 AI 사진이 전부 1024×1024이고 진짜 사진은 더 작아서,
      사진 전체를 덮게 자르면 AI 사진만 조각이 많아져 조각 수로 답을 맞히는 꼼수가 생긴다.
      가운데 60% 안에 자리가 5개보다 적은 작은 사진만 있는 자리를 다 쓴다 (validation·시험 1의 진짜·AI 사진은 크기 분포가 같다).
    - 점수 = 조각 로짓 평균의 시그모이드. 기준값은 Exp 4·5와 같은 방법(best_threshold)으로 validation에서만 고른다.
    - 위 설정(5개, 절반, 로짓 평균)은 시험 점수를 보기 전에 정했고, 결과를 보고 바꾸지 않는다.

실행 (저장소 맨 위 폴더에서):
    python results/장성준/commfor_multicrop.py score       # validation 2,344 + 시험 2,500장 (사진마다 조각 4개 더, 멈춰도 이어서 함)
    # 코어가 여럿이면 나눠서 동시에: ... score --part 0/2 & ... score --part 1/2  (같은 파일에 겹치지 않게 모인다)
    python results/장성준/commfor_multicrop.py threshold   # 기준값 고르기 → data/commfor/preds_commfor384_multicrop.csv
결과:
    results/장성준/commfor384_multicrop_scores.csv          사진마다 고른 조각 위치·무늬 양·로짓, 로짓 평균, 점수
    results/장성준/commfor384_multicrop_scores_parity.json  첫 조각을 다시 계산해 Exp 5 점수와 같은지 확인한 결과
    results/장성준/commfor_multicrop_threshold.json         기준값, validation·시험 정확도
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import commfor_texture as ct
from commfor_norm import TEST_SPLITS, best_threshold, read_csv  # noqa: E402  (Exp 4·5와 같은 기준값 규칙)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CROP, SEARCH, STRIDE, JPEG_QUALITY = ct.CROP, ct.SEARCH, ct.STRIDE, ct.JPEG_QUALITY
K = 5                  # 사진마다 보는 조각 수
MAX_OVERLAP = 0.5      # 새 조각이 이미 고른 조각과 겹쳐도 되는 넓이 (조각 넓이 대비)
PARITY_ATOL = 1e-3     # 다시 계산한 첫 조각 로짓과 Exp 5 점수(로짓으로 되돌린 값)의 허용 차이
FIELDS = ["image_id", "split", "label", "n_crops", "lefts", "tops", "textures", "logits", "mean_logit", "score"]


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def to_logit(p: float) -> float:
    """점수(0~1) → 로짓. Exp 5 점수를 다시 쓸 때."""
    return math.log(p) - math.log1p(-p)


def overlap(a: tuple[int, int], b: tuple[int, int], size: int = CROP) -> float:
    """두 조각 (left, top)이 겹치는 넓이 / 조각 넓이."""
    dx = max(0, size - abs(a[0] - b[0]))
    dy = max(0, size - abs(a[1] - b[1]))
    return dx * dy / size ** 2


def candidates(gray: np.ndarray, size: int = CROP, keep: float = SEARCH, stride: int = STRIDE) -> list[tuple]:
    """Exp 5와 같은 후보 자리 전부를 (무늬 양, 가운데까지 거리², left, top)로, 무늬 많은 순 → 가운데 가까운 순."""
    h, w = gray.shape
    lap = ct.laplacian(gray)
    ii = np.zeros((h + 1, w + 1))
    ii[1:, 1:] = lap.cumsum(0).cumsum(1)
    ys = np.array(ct.axis_starts(h, size, keep, stride))[:, None]
    xs = np.array(ct.axis_starts(w, size, keep, stride))[None, :]
    sums = ii[ys + size, xs + size] - ii[ys, xs + size] - ii[ys + size, xs] + ii[ys, xs]
    cy, cx = (h - size) // 2, (w - size) // 2
    out = [(float(sums[i, j]) / size ** 2, (int(ys[i, 0]) - cy) ** 2 + (int(xs[0, j]) - cx) ** 2,
            int(xs[0, j]), int(ys[i, 0])) for i in range(ys.shape[0]) for j in range(xs.shape[1])]
    out.sort(key=lambda c: (-c[0], c[1], c[3], c[2]))
    return out


def pick_crops(gray: np.ndarray, k: int = K, max_overlap: float = MAX_OVERLAP, size: int = CROP,
               keep: float = SEARCH, stride: int = STRIDE) -> list[dict] | None:
    """조각 k개 [{left, top, texture}]. 첫 조각은 Exp 5 조각. 사진이 size보다 작으면 None (Exp 5와 같음)."""
    first = ct.search(gray, size, keep, stride)
    if first is None:
        return None
    chosen = {(first["left"], first["top"]): first["texture"]}
    rest = [(left, top, tex) for tex, _, left, top in candidates(gray, size, keep, stride)
            if (left, top) not in chosen]
    for left, top, tex in rest:  # 1차: 이미 고른 조각과 절반 넘게 겹치지 않는 것만
        if len(chosen) >= k:
            break
        if all(overlap((left, top), c, size) <= max_overlap for c in chosen):
            chosen[(left, top)] = tex
    for left, top, tex in rest:  # 2차: 모자라면 무늬 많은 순서로 채움
        if len(chosen) >= k:
            break
        chosen.setdefault((left, top), tex)
    return [{"left": left, "top": top, "texture": tex} for (left, top), tex in chosen.items()]


def crop_logit(det, rgb, left: int, top: int) -> float:
    """조각을 Exp 5와 같은 방식(JPEG 95)으로 저장했다가 열어 CommFor 로짓을 낸다."""
    with Image.open(io.BytesIO(ct.crop_jpeg(rgb, left, top))) as crop:
        return det.logit_normalized(crop.convert("RGB"))


def first_crop_or_stop(image_id: str, picks: list[dict], exp5: dict) -> dict:
    e = exp5.get(image_id)
    if e is None or (picks[0]["left"], picks[0]["top"]) != (int(e["left"]), int(e["top"])):
        raise SystemExit(f"{image_id}: 첫 조각 {(picks[0]['left'], picks[0]['top'])}이 Exp 5 조각과 달라요. "
                         "Exp 5 점수 파일과 조각 고르는 설정이 같은지 확인해 주세요.")
    return e


def parity_check(det, rows: list[dict], data: Path, exp5: dict, n: int) -> dict:
    """validation n장은 첫 조각을 다시 계산해서, Exp 5 점수를 로짓으로 되돌린 값과 같은지 본다."""
    worst, checked = 0.0, 0
    for r in [r for r in rows if r["split"] == "validation"][:n]:
        with Image.open(data / "ai_photos" / r["image_path"]) as im:
            rgb = im.convert("RGB")
        picks = pick_crops(np.asarray(rgb.convert("L"), dtype=np.float32))
        e = first_crop_or_stop(r["image_id"], picks, exp5)
        z = crop_logit(det, rgb, picks[0]["left"], picks[0]["top"])
        diff = abs(z - to_logit(float(e["score"])))
        worst = max(worst, diff)
        checked += 1
        if diff > PARITY_ATOL:
            raise SystemExit(f"{r['image_id']}: 다시 계산한 첫 조각 로짓 {z:.6g}가 Exp 5 점수와 달라요 "
                             f"(차이 {diff:.3g}). 모델·전처리가 Exp 5와 같은지 확인해 주세요.")
    return {"images": checked, "max_abs_logit_diff": worst, "rule": f"|로짓 차이| ≤ {PARITY_ATOL}"}


def score(data: Path, out: Path, exp5_csv: Path, parity: int, det=None, part: str = "0/1") -> int:
    rows = [r for r in read_csv(data / "ai_photos" / "ai_photos.csv")
            if (r["split"] == "validation" or r["split"] in TEST_SPLITS) and r["normalized_path"]]
    k_part, n_part = (int(x) for x in part.split("/"))
    mine = {r["image_id"] for i, r in enumerate(rows) if i % n_part == k_part}
    exp5 = {r["image_id"]: r for r in read_csv(exp5_csv)}
    if det is None:
        from commfor_numpy import CommForDetector
        det = CommForDetector()
    check = parity_check(det, rows, data, exp5, parity)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.stem}_parity.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exp 5 점수와 같은지 확인: {check['images']}장, 최대 로짓 차이 {check['max_abs_logit_diff']:.2e}", flush=True)
    has_header = out.exists() and out.stat().st_size > 0  # 다른 코어가 머리줄만 써 둔 파일이어도 다시 쓰지 않는다
    done = {r["image_id"] for r in read_csv(out)} if has_header else set()
    todo = [r for r in rows if r["image_id"] not in done and r["image_id"] in mine]
    started = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not has_header:
            writer.writeheader()
            f.flush()
        for k, r in enumerate(todo, 1):
            with Image.open(data / "ai_photos" / r["image_path"]) as im:
                rgb = im.convert("RGB")
            picks = pick_crops(np.asarray(rgb.convert("L"), dtype=np.float32))
            e = first_crop_or_stop(r["image_id"], picks, exp5)
            logits = [to_logit(float(e["score"]))] + [crop_logit(det, rgb, p["left"], p["top"]) for p in picks[1:]]
            mean = sum(logits) / len(logits)
            writer.writerow({"image_id": r["image_id"], "split": r["split"], "label": r["label"],
                             "n_crops": len(picks), "lefts": ";".join(str(p["left"]) for p in picks),
                             "tops": ";".join(str(p["top"]) for p in picks),
                             "textures": ";".join(f"{p['texture']:.4f}" for p in picks),
                             "logits": ";".join(f"{z:.9g}" for z in logits), "mean_logit": f"{mean:.9g}",
                             "score": f"{sigmoid(mean):.12g}"})
            f.flush()
            if k % 50 == 0 or k == len(todo):
                rate = (time.time() - started) / k
                print(f"  [{part}] {k:,}/{len(todo):,}장 · 남은 시간 약 {rate * (len(todo) - k) / 60:.0f}분", flush=True)
    print(f"완료 → {out}", flush=True)
    return 0


def count_scores(rows: list[dict], k: int) -> dict[str, float]:
    """사진마다 앞에서부터 k개 조각(조각이 k개보다 적으면 있는 만큼)의 로짓 평균 → 점수."""
    out = {}
    for r in rows:
        z = [float(x) for x in r["logits"].split(";")][:k]
        out[r["image_id"]] = sigmoid(sum(z) / len(z))
    return out


def predictions_by_count(rows: list[dict], max_k: int = K) -> dict[int, dict]:
    """조각 수 1~max_k마다 기준값을 validation에서 다시 골라 낸 시험 사진 판정.

    Exp 6 결과를 본 뒤의 분석용이다 (조각 수를 고르는 데 쓰지 않는다). k = 1은 Exp 5, k = K는 Exp 6과 같다.
    """
    val = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] in TEST_SPLITS]
    out = {}
    for k in range(1, max_k + 1):
        s = count_scores(rows, k)
        t = best_threshold([int(r["label"]) for r in val], [s[r["image_id"]] for r in val])
        out[k] = {"threshold": t, "preds": {r["image_id"]: int(s[r["image_id"]] >= t) for r in test},
                  "labels": {r["image_id"]: int(r["label"]) for r in test}}
    return out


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
    full = lambda part: float(np.mean([int(r["n_crops"]) == K for r in part])) if part else None  # noqa: E731
    info = {"model": "OwensLab/commfor-model-384 (numpy, commfor_numpy.py)",
            "photos": (f"무늬가 많은 {CROP}×{CROP} 조각 {K}개 (첫 조각 = Exp 5 조각, 가운데 {SEARCH:.0%} 안, {STRIDE}px 간격, "
                       f"서로 넓이 {MAX_OVERLAP:.0%} 넘게 안 겹치게, 모자라면 무늬 순서로 채움), JPEG {JPEG_QUALITY}"),
            "crops": K, "max_overlap": MAX_OVERLAP, "aggregation": "조각 로짓 평균 → 시그모이드",
            "threshold": t,
            "threshold_rule": "validation 정확도 최대, 점수 ≥ 기준값이면 AI (Exp 4·5·YuMin best_threshold와 같음)",
            "val_accuracy": val_acc, "val_images": len(val), "test_images": len(test), "test_accuracy": test_acc,
            "val_full_crops_share": full(val), "test_full_crops_share": full(test),
            "parity_with_exp5": json.loads(parity_json.read_text(encoding="utf-8")) if parity_json.exists() else None}
    info_json.parent.mkdir(parents=True, exist_ok=True)
    info_json.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"기준값 {t:.6g} (validation 정확도 {val_acc:.4f}, {len(val):,}장) · 시험 정확도 {test_acc:.4f} → {preds_csv}")
    return 0


def main(argv: list[str] | None = None, detector=None) -> int:
    parser = argparse.ArgumentParser(description="Exp 6: 무늬가 많은 조각 5개의 CommFor 로짓 평균으로 판정")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="validation·시험 사진마다 조각 5개를 고르고 CommFor 점수 내기")
    s.add_argument("--data", default=str(REPO_ROOT / "data"))
    s.add_argument("--out", default=str(HERE / "commfor384_multicrop_scores.csv"))
    s.add_argument("--exp5", default=str(HERE / "commfor384_texture_scores.csv"),
                   help="Exp 5 점수 (첫 조각 점수를 다시 쓰고, 조각 위치가 같은지 확인)")
    s.add_argument("--parity", type=int, default=20, help="첫 조각을 다시 계산해 Exp 5와 비교할 validation 사진 수")
    s.add_argument("--part", default="0/1", help="K/N: N개로 나눈 것 중 K번째만 (코어마다 하나씩 동시에 돌릴 때)")
    t = sub.add_parser("threshold", help="validation에서 기준값 고르고 시험 판정 쓰기")
    t.add_argument("--scores", default=str(HERE / "commfor384_multicrop_scores.csv"))
    t.add_argument("--preds", default=str(REPO_ROOT / "data" / "commfor" / "preds_commfor384_multicrop.csv"))
    t.add_argument("--info", default=str(HERE / "commfor_multicrop_threshold.json"))
    args = parser.parse_args(argv)
    if args.cmd == "score":
        return score(Path(args.data), Path(args.out), Path(args.exp5), args.parity, detector, args.part)
    return threshold(Path(args.scores), Path(args.preds), Path(args.info))


if __name__ == "__main__":
    sys.exit(main())
