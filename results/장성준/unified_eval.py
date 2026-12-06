#!/usr/bin/env python3
"""통일 평가 세트(시험 6,250문항, 5종류)에서 우리 아키텍처 실험 Exp 1–6 (팀 실험 계획의 공통 아키텍처).

판정 흐름 (실험 계획 PDF): 모듈 1 사진 진위와 모듈 2 글 사실 여부를 보고, 둘 다 진짜일 때만 모듈 3 맥락을 본다.
하나라도 걸리면 FALSE, 셋 다 통과하면 TRUE.
    모듈 1 사진  UnivFD (univfd_normalized.py) 또는 CommFor 384 (commfor_norm.py: 가운데 조각, commfor_texture.py: 무늬가
                 가장 많은 조각, commfor_multicrop.py: 무늬가 많은 조각 5개의 평균). 기준값은 모두 validation에서 고른 값
    모듈 2 글    Claude Haiku 5.5 판정 (factcheck.py). 거짓일 확률 0.5 이상이면 거짓. 웹 검색 있음/없음
    모듈 3 맥락  CLIP ViT-L/14 사진 특징과 글 특징의 코사인 유사도가 기준값보다 낮으면 안 맞음.
                 사진은 원본을 쓴다 (정규화 사진은 가운데 256×256만 남아 글과 맞춰 볼 내용이 잘린다.
                 정규화는 1단계에서 진짜·AI 사진의 형식 차이로 맞히는 것을 막으려는 것이라 3단계와는 상관없다).
                 기준값은 통일 validation의 TT(맞는 짝)와 TT_x(다른 사건의 사실 글) 문항에서 정확도가 가장 높은 값
실험 (Exp 2와 하나씩만 다르게 해서 각 요소의 효과를 본다):
    Exp 1  UnivFD + Claude(웹 검색)                맥락 모듈 없음
    Exp 2  UnivFD + Claude(웹 검색) + CLIP 맥락    메인
    Exp 3  UnivFD + Claude(검색 없이) + CLIP 맥락  웹 검색 효과
    Exp 4  CommFor + Claude(웹 검색) + CLIP 맥락   사진 모델 효과
    Exp 5  Exp 4에서 1단계 조각만 무늬가 가장 많은 곳으로 (가운데 대신)   조각 위치 효과 (Exp 4와 비교)
    Exp 6  Exp 5에서 1단계 조각만 1개 → 무늬가 많은 5개의 로짓 평균으로      조각 수 효과 (Exp 5와 비교)

실행 (저장소 맨 위 폴더에서):
    python data_preparation/prepare_all.py          # unified_test.csv, unified_val.csv
    python results/장성준/univfd_normalized.py      # 사진 특징과 UnivFD 점수
    python results/장성준/commfor_norm.py threshold   # Exp 4 CommFor 판정 (기준값은 정규화 validation에서, commfor_norm.py 참고)
    python results/장성준/commfor_texture.py score && python results/장성준/commfor_texture.py threshold   # Exp 5
    python results/장성준/commfor_multicrop.py score && python results/장성준/commfor_multicrop.py threshold   # Exp 6
    python results/장성준/unified_eval.py
글 판정은 저장소에 있는 factcheck_scores.csv(웹 검색), factcheck_nosearch_scores.csv(검색 없이)를 쓴다.
결과:
    reports/data/unified_predictions.csv  문항마다 모듈 판정과 실험별 최종 판정 (글·사진 원문은 넣지 않음)
    reports/data/unified_context.json     맥락 모듈 기준값과 validation 성능
    data/unified_eval/text_features.npz   CLIP 글 특징 (다시 실행할 때 재사용, 깃에 올라가지 않음)
    data/unified_eval/features/orig-*     원본 사진 CLIP 특징 (다시 실행할 때 재사용)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from factcheck import text_id  # noqa: E402

CLIP_MODEL = "Xenova/clip-vit-large-patch14"
TEXT_THRESHOLD = 0.5
STEP = 0.001  # 맥락 기준값 후보 간격
TYPES = ["TT", "TT_x", "TF", "FT", "FF"]
# 이름: (사진 판정기, 글 판정, 맥락 모듈 사용)
EXPERIMENTS = {"exp1": ("univfd", "search", False), "exp2": ("univfd", "search", True),
               "exp3": ("univfd", "nosearch", True), "exp4": ("commfor", "search", True),
               "exp5": ("commfor_texture", "search", True), "exp6": ("commfor_multicrop", "search", True)}
PRED_FIELDS = ["item_id", "split", "type", "label", "image_id", "text_id", "univfd_score", "image_univfd",
               "commfor_score", "image_commfor", "commfor_texture_score", "image_commfor_texture",
               "commfor_multicrop_score", "image_commfor_multicrop",
               "p_false_search", "text_search", "p_false_nosearch", "text_nosearch", "cosine", "context", *EXPERIMENTS]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_cached_features(folder: Path) -> dict[str, np.ndarray]:
    """univfd.embed가 저장한 특징(ids.txt + 0000.npy …)을 읽기만 한다. 다시 계산하거나 지우지 않는다."""
    ids = (folder / "ids.txt").read_text(encoding="utf-8").split("\n")
    parts = sorted(folder.glob("[0-9][0-9][0-9][0-9].npy"))
    feats = np.concatenate([np.load(p) for p in parts]) if parts else np.zeros((0, 0), np.float32)
    if len(feats) != len(ids):
        raise SystemExit(f"{folder}: 특징 수({len(feats)})가 사진 수({len(ids)})와 달라요. "
                         "python results/장성준/univfd_normalized.py 를 다시 실행해 주세요.")
    return dict(zip(ids, feats))


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """줄마다 코사인 유사도."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def pick_context_threshold(cos: np.ndarray, mismatch: np.ndarray) -> tuple[float, float]:
    """유사도 < 기준값이면 안 맞음. 정확도가 가장 높은 기준값(0.001 간격), 같으면 그 구간의 가운데. → (기준값, 정확도)"""
    lo, hi = np.floor(cos.min() / STEP) * STEP, np.ceil(cos.max() / STEP) * STEP
    cands = np.round(np.arange(lo, hi + STEP / 2, STEP), 3)
    accs = np.array([((cos < t) == mismatch).mean() for t in cands])
    best = np.flatnonzero(accs == accs.max())
    k = best[len(best) // 2]
    return float(cands[k]), float(accs[k])


def verdict(image_fake, text_false, mismatch) -> np.ndarray:
    """True면 허위(FALSE). 사진·글 하나라도 걸리면 허위, 둘 다 진짜일 때만 맥락을 본다 (mismatch가 None이면 맥락 모듈 없음)."""
    flagged = np.asarray(image_fake, bool) | np.asarray(text_false, bool)
    if mismatch is None:
        return flagged
    return flagged | (~flagged & np.asarray(mismatch, bool))


def load_items(path: Path, photo_id: dict) -> list[dict]:
    rows = read_csv(path)
    for r in rows:
        r["image_id"], r["text_id"] = photo_id[r["image_path"]], text_id(r["text"])
    return rows


def require(items: list[dict], table: dict, key: str, name: str, hint: str) -> None:
    missing = [r["item_id"] for r in items if r[key] not in table]
    if missing:
        raise SystemExit(f"{name}이 없는 문항이 {len(missing):,}개예요 (예: {missing[0]}). 먼저 {hint}")


def original_photo_features(items: list[dict], data: Path, image_model) -> dict[str, np.ndarray]:
    """원본 사진의 CLIP 특징 (분할마다 data/unified_eval/features/orig-<분할>에 저장, 다시 실행하면 재사용)."""
    import univfd
    feats = {}
    for split in sorted({r["split"] for r in items}):
        paths = sorted({r["image_path"] for r in items if r["split"] == split})
        ids = [next(r["image_id"] for r in items if r["image_path"] == p) for p in paths]
        vecs = univfd.embed(f"orig-{split}", ids, lambda k, paths=paths: univfd.open_rgb(data / "ai_photos" / paths[k]),
                            image_model, data / "unified_eval" / "features")
        feats.update(zip(ids, vecs))
    return feats


def main(argv: list[str] | None = None, text_encoder=None, image_model=None) -> int:
    parser = argparse.ArgumentParser(description="통일 평가 세트에서 Exp 1–6 (사진·글·맥락 모듈)")
    parser.add_argument("--data", default=str(REPO_ROOT / "data"))
    parser.add_argument("--image-dir", default=None, help="univfd_normalized.py 결과 폴더 (기본: data/univfd_norm)")
    parser.add_argument("--commfor", default=None,
                        help="CommFor 판정 (image_id, pred, score). 기본: data/commfor/preds_commfor384_normval_norm.csv")
    parser.add_argument("--commfor-texture", default=None,
                        help="Exp 5 CommFor 판정 (무늬 조각). 기본: data/commfor/preds_commfor384_texture.csv")
    parser.add_argument("--commfor-multicrop", default=None,
                        help="Exp 6 CommFor 판정 (무늬 조각 5개 평균). 기본: data/commfor/preds_commfor384_multicrop.csv")
    parser.add_argument("--factcheck", default=str(HERE / "factcheck_scores.csv"), help="글 판정 (웹 검색)")
    parser.add_argument("--factcheck-nosearch", default=str(HERE / "factcheck_nosearch_scores.csv"), help="글 판정 (검색 없이)")
    parser.add_argument("--out", default=str(REPO_ROOT / "reports" / "data"))
    parser.add_argument("--backend", default="auto", choices=["auto", "openvino", "onnxruntime"])
    parser.add_argument("--context-photos", default="original", choices=["original", "normalized"],
                        help="3단계 맥락에 넣을 사진 (기본: 원본. normalized는 univfd_normalized.py가 저장한 정규화 사진 특징)")
    args = parser.parse_args(argv)

    data, out = Path(args.data), Path(args.out)
    image_dir = Path(args.image_dir) if args.image_dir else data / "univfd_norm"
    commfor_csv = Path(args.commfor) if args.commfor else data / "commfor" / "preds_commfor384_normval_norm.csv"
    texture_csv = Path(args.commfor_texture) if args.commfor_texture else data / "commfor" / "preds_commfor384_texture.csv"
    multicrop_csv = (Path(args.commfor_multicrop) if args.commfor_multicrop
                     else data / "commfor" / "preds_commfor384_multicrop.csv")
    need = {"통일 시험 세트": (data / "ai_photos" / "unified_test.csv", "python data_preparation/prepare_all.py"),
            "통일 validation 세트": (data / "ai_photos" / "unified_val.csv", "python data_preparation/prepare_all.py"),
            "UnivFD 점수": (image_dir / "scores.csv", "python results/장성준/univfd_normalized.py"),
            "CommFor 판정": (commfor_csv, "python results/장성준/commfor_norm.py threshold"),
            "CommFor 판정(무늬 조각)": (texture_csv, "python results/장성준/commfor_texture.py score 와 threshold"),
            "CommFor 판정(무늬 조각 5개)": (multicrop_csv, "python results/장성준/commfor_multicrop.py score 와 threshold"),
            "글 판정(웹 검색)": (Path(args.factcheck), "python results/장성준/factcheck.py --export …"),
            "글 판정(검색 없이)": (Path(args.factcheck_nosearch), "python results/장성준/factcheck.py --no-search --export …")}
    for name, (path, hint) in need.items():
        if not path.exists():
            raise SystemExit(f"{name} 파일이 없어요 ({path}). 먼저 {hint} 를 실행해 주세요.")
    started = time.time()

    photo_id = {r["image_path"]: r["image_id"] for r in read_csv(data / "ai_photos" / "ai_photos.csv")}
    test = load_items(data / "ai_photos" / "unified_test.csv", photo_id)
    val = load_items(data / "ai_photos" / "unified_val.csv", photo_id)
    head = json.loads((image_dir / "head.json").read_text(encoding="utf-8"))
    univfd = {r["image_id"]: float(r["score"]) for r in read_csv(image_dir / "scores.csv")}
    commfor = {r["image_id"]: (int(r["pred"]), float(r["score"])) for r in read_csv(commfor_csv)}
    texture = {r["image_id"]: (int(r["pred"]), float(r["score"])) for r in read_csv(texture_csv)}
    multicrop = {r["image_id"]: (int(r["pred"]), float(r["score"])) for r in read_csv(multicrop_csv)}
    fact = {"search": {r["text_id"]: float(r["p_false"]) for r in read_csv(Path(args.factcheck))},
            "nosearch": {r["text_id"]: float(r["p_false"]) for r in read_csv(Path(args.factcheck_nosearch))}}
    require(test, univfd, "image_id", "UnivFD 점수", "python results/장성준/univfd_normalized.py 를 실행해 주세요.")
    require(test, commfor, "image_id", "CommFor 판정", "--commfor 파일을 확인해 주세요.")
    require(test, texture, "image_id", "CommFor 판정(무늬 조각)", "--commfor-texture 파일을 확인해 주세요.")
    require(test, multicrop, "image_id", "CommFor 판정(무늬 조각 5개)", "--commfor-multicrop 파일을 확인해 주세요.")
    require(test, fact["search"], "text_id", "글 판정(웹 검색)",
            "python results/장성준/factcheck.py 를 실행하고 --export 로 저장해 주세요.")
    require(test, fact["nosearch"], "text_id", "글 판정(검색 없이)",
            "python results/장성준/factcheck.py --no-search 를 실행하고 --export 로 저장해 주세요.")

    import match_clip  # 글 특징: match_clip.py와 같은 CLIP 글 인코더·저장 방식
    both = test + val
    print(f"[1/3] CLIP 특징 (사진: {'원본' if args.context_photos == 'original' else '정규화'}, "
          "새로 계산하거나 저장해 둔 것)", flush=True)
    if args.context_photos == "original":
        feats = original_photo_features(both, data, image_model or match_clip.LazyImageModel(args.backend))
    else:
        feats = {}
        for split in sorted({r["split"] for r in both}):
            feats.update(load_cached_features(image_dir / "features" / f"norm-{split}"))
    require(both, feats, "image_id", "사진 특징", "python results/장성준/univfd_normalized.py 를 실행해 주세요.")
    text_encoder = text_encoder or match_clip.load_text_encoder(args.backend)
    txt = match_clip.embed_texts([r["text"] for r in both], text_encoder, data / "unified_eval" / "text_features.npz")
    for r, c in zip(both, cosine(np.stack([feats[r["image_id"]] for r in both]), txt)):
        r["cosine"] = float(c)

    print("[2/3] 맥락 기준값 고르기 (validation TT vs TT_x)", flush=True)
    sel = [r for r in val if r["type"] in ("TT", "TT_x")]
    cos_val = np.array([r["cosine"] for r in sel])
    mism_val = np.array([r["is_mismatch"] == "1" for r in sel])
    threshold, val_acc = pick_context_threshold(cos_val, mism_val)
    print(f"  기준값 {threshold:.3f} (validation 정확도 {val_acc:.4f}, {len(sel):,}문항)", flush=True)

    print("[3/3] 실험별 최종 판정", flush=True)
    image_fake = {"univfd": np.array([univfd[r["image_id"]] >= head["threshold"] for r in test]),
                  "commfor": np.array([commfor[r["image_id"]][0] == 1 for r in test]),
                  "commfor_texture": np.array([texture[r["image_id"]][0] == 1 for r in test]),
                  "commfor_multicrop": np.array([multicrop[r["image_id"]][0] == 1 for r in test])}
    text_false = {m: np.array([fact[m][r["text_id"]] >= TEXT_THRESHOLD for r in test]) for m in fact}
    mismatch = np.array([r["cosine"] < threshold for r in test])
    preds = {e: verdict(image_fake[img], text_false[txt_mode], mismatch if ctx else None)
             for e, (img, txt_mode, ctx) in EXPERIMENTS.items()}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "unified_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        writer.writeheader()
        for k, r in enumerate(test):
            writer.writerow({
                "item_id": r["item_id"], "split": r["split"], "type": r["type"], "label": r["label"],
                "image_id": r["image_id"], "text_id": r["text_id"],
                "univfd_score": f"{univfd[r['image_id']]:.6f}", "image_univfd": "FAKE" if image_fake["univfd"][k] else "REAL",
                "commfor_score": f"{commfor[r['image_id']][1]:.6f}",
                "image_commfor": "FAKE" if image_fake["commfor"][k] else "REAL",
                "commfor_texture_score": f"{texture[r['image_id']][1]:.6f}",
                "image_commfor_texture": "FAKE" if image_fake["commfor_texture"][k] else "REAL",
                "commfor_multicrop_score": f"{multicrop[r['image_id']][1]:.6f}",
                "image_commfor_multicrop": "FAKE" if image_fake["commfor_multicrop"][k] else "REAL",
                "p_false_search": fact["search"][r["text_id"]], "text_search": "FALSE" if text_false["search"][k] else "TRUE",
                "p_false_nosearch": fact["nosearch"][r["text_id"]],
                "text_nosearch": "FALSE" if text_false["nosearch"][k] else "TRUE",
                "cosine": f"{r['cosine']:.6f}", "context": "MISMATCH" if mismatch[k] else "MATCH",
                **{e: "FALSE" if preds[e][k] else "TRUE" for e in EXPERIMENTS}})
    info = {"model": CLIP_MODEL, "photos": args.context_photos,
            "rule": "cosine < threshold → MISMATCH (사진·글 둘 다 진짜일 때만 적용)",
            "threshold": threshold, "val_accuracy": val_acc, "val_items": len(sel),
            "val_match_mean_cosine": float(cos_val[~mism_val].mean()) if (~mism_val).any() else None,
            "val_mismatch_mean_cosine": float(cos_val[mism_val].mean()) if mism_val.any() else None,
            "image_threshold_univfd": head["threshold"], "text_threshold": TEXT_THRESHOLD, "test_items": len(test)}
    (out / "unified_context.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    label = np.array([r["label"] == "FALSE" for r in test])
    for e in EXPERIMENTS:
        print(f"  {e}: 정확도 {(preds[e] == label).mean() * 100:.2f}%", flush=True)
    print(f"완료 ({(time.time() - started) / 60:.1f}분) → {out / 'unified_predictions.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
