#!/usr/bin/env python3
"""카드에서 사진 위치를 YOLO로 자동으로 찾아 잘라내고, AI 사진 판정(UnivFD 방식)을 다시 한다.

카드 편집 실험에서는 카드를 만들 때 기록해 둔 사진 위치(정답 상자)로 사진을 잘랐다. 실제 카드뉴스에서는
위치를 모르니, 이미 학습된 문서 레이아웃 모델 DocLayout-YOLO(DocStructBench, 우리 카드로 학습하지 않음)로
'figure'(그림) 상자를 찾는다.
    - 그림을 여러 개 찾으면 가장 확신하는 것 하나를 쓴다 (확신 0.25 이상).
    - 하나도 못 찾으면 카드 전체로 판정한다.
판정은 univfd.py가 학습한 분류기를 그대로 쓰고, 기준(0.5)도 바꾸지 않는다.

모델: Hugging Face anyformat/doclayout-yolo-docstructbench 의 model.onnx
      (공식 DocLayout-YOLO DocStructBench 모델을 doclayout_yolo 0.0.4로 ONNX로 바꾼 것, AGPL-3.0)

실행 (저장소 맨 위 폴더에서, univfd.py를 먼저 실행한 뒤):
    python results/장성준/yolo_crop.py                         # 교차 시험 카드 5,000장 (CPU 2코어로 약 2시간)
    python results/장성준/yolo_crop.py --splits test1_nyt_mj   # test1만 (약 25분)
결과 (data/ 폴더는 깃에 올라가지 않는다):
    data/yolo_crop/boxes.csv    카드마다 찾은 상자, 확신, 정답 상자와 겹친 정도(IoU). 중간에 멈춰도 이어서 한다.
    data/yolo_crop/features/    잘라낸 사진의 특징
    data/yolo_crop/scores.csv   카드마다 AI일 확률 (input = yolo)
    data/yolo_crop/summary.csv  split·템플릿마다 찾은 비율, IoU, 정확도 (카드 전체·정답 위치로 자른 사진과 비교)
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
import match_clip  # noqa: E402  (새로 계산할 사진이 있을 때만 CLIP 불러오기)
import score_cards  # noqa: E402
import univfd  # noqa: E402

MODEL_REPO, MODEL_FILE = "anyformat/doclayout-yolo-docstructbench", "model.onnx"
SIZE = 1024        # DocLayout-YOLO 입력 크기
FIGURE = 3         # DocLayout-YOLO 클래스 번호: 3 = figure(그림)
CONF = 0.25        # 이보다 확신이 낮은 그림은 버린다
THRESHOLD = 0.5
TEMPLATES = ["photo_top", "title_top", "text_heavy", "photo_full"]
BOX_FIELDS = ["card_id", "split", "template", "found", "score", "x1", "y1", "x2", "y2", "iou"]
SUMMARY_FIELDS = ["split", "template", "n", "found", "mean_iou", "acc_card", "acc_crop", "acc_yolo", "auc_yolo",
                  "real_yolo", "ai_yolo"]


# ---------------------------------------------------------------------------
# 상자 찾기
# ---------------------------------------------------------------------------
def letterbox(img: Image.Image, size: int = SIZE):
    """비율을 지키며 size×size 안에 넣고 남는 곳은 회색(114)으로 채운다. → (1,3,size,size) 0~1, 배율, 왼쪽·위 여백."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = round(w * scale), round(h * scale)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None], scale, px, py


def to_card_box(det, scale: float, pad_x: int, pad_y: int, card_size) -> tuple[int, int, int, int]:
    """레터박스 좌표의 상자 → 카드 좌표 (정수, 카드 밖은 잘라낸다)."""
    w, h = card_size

    def clip(v, hi):
        return int(min(max(round(v), 0), hi))

    return (clip((det[0] - pad_x) / scale, w), clip((det[1] - pad_y) / scale, h),
            clip((det[2] - pad_x) / scale, w), clip((det[3] - pad_y) / scale, h))


def pick_figure(out: np.ndarray, conf: float = CONF):
    """YOLO 출력 (N, 6: x1 y1 x2 y2 확신 클래스)에서 확신이 가장 높은 그림 하나. 없으면 None."""
    figs = out[(np.round(out[:, 5]) == FIGURE) & (out[:, 4] >= conf)]
    return figs[figs[:, 4].argmax()] if len(figs) else None


def iou(a, b) -> float:
    """두 상자 (x1, y1, x2, y2)가 겹친 넓이 ÷ 합친 넓이. 1이면 같은 상자."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_detector():
    """레터박스 사진 (1,3,1024,1024) → YOLO 출력 (1,300,6) 함수."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 1  # 기본값은 코어 하나만 써서 두 배 가까이 느렸다
    session = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), opts, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0]


def find_boxes(cards: list[dict], data: Path, path: Path, detector) -> dict:
    """카드마다 그림 상자를 찾아 path에 한 줄씩 쓴다. 이미 찾은 카드는 건너뛴다."""
    done = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            done = {r["card_id"]: r for r in csv.DictReader(f)}
    todo = [c for c in cards if c["card_id"] not in done]
    if not todo:
        return done
    detector = detector or load_detector()
    new_file, started = not path.exists(), time.time()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BOX_FIELDS)
        if new_file:
            writer.writeheader()
        for k, c in enumerate(todo, start=1):
            img = univfd.open_rgb(data / "cards" / c["card_path"])
            x, scale, px, py = letterbox(img)
            best = pick_figure(np.asarray(detector(x))[0])
            row = {"card_id": c["card_id"], "split": c["split"], "template": c["template"]}
            if best is None:  # 그림을 못 찾으면 카드 전체로 판정한다
                row.update(found=0, score="", x1=0, y1=0, x2=img.width, y2=img.height, iou="")
            else:
                box = to_card_box(best[:4], scale, px, py, img.size)
                gt = tuple(int(c[key]) for key in ("box_x1", "box_y1", "box_x2", "box_y2"))
                row.update(found=1, score=f"{best[4]:.4f}", x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                           iou=f"{iou(box, gt):.4f}")
            writer.writerow(row)
            f.flush()
            done[c["card_id"]] = {key: str(v) for key, v in row.items()}
            if k % 100 == 0 or k == len(todo):
                spent = time.time() - started
                print(f"  상자 찾기: {k}/{len(todo)}장 ({spent / 60:.1f}분, 남은 시간 약 {spent / k * (len(todo) - k) / 60:.0f}분)",
                      flush=True)
    return done


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None, detector=None, model=None) -> int:
    parser = argparse.ArgumentParser(description="YOLO로 카드에서 사진 위치를 찾아 AI 사진 판정 (UnivFD 방식)")
    parser.add_argument("--data", default=str(REPO_ROOT / "data"), help="prepare_all.py·make_cards.py로 받은 data 폴더")
    parser.add_argument("--out", default=None, help="결과 폴더 (기본: data/yolo_crop)")
    parser.add_argument("--splits", nargs="+", default=univfd.TEST_SPLITS, choices=univfd.TEST_SPLITS)
    parser.add_argument("--backend", default="auto", choices=["auto", "openvino", "onnxruntime"])
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "yolo_crop"
    head_path, cards_csv = data / "univfd" / "head.pkl", data / "cards" / "cards.csv"
    if not head_path.exists():
        raise SystemExit("분류기가 없어요. 먼저 python results/장성준/univfd.py 를 실행해 주세요.")
    if not cards_csv.exists():
        raise SystemExit("카드가 없어요. 먼저 python data_preparation/cards/make_cards.py 를 실행해 주세요.")
    head = pickle.loads(head_path.read_bytes())
    with open(cards_csv, newline="", encoding="utf-8") as f:  # AI 사진 판정은 교차 시험 카드로 (univfd.py와 같음)
        cards = [r for r in csv.DictReader(f) if r["cross_item_id"] and r["split"] in args.splits]
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] 사진 위치 찾기 (DocLayout-YOLO, 카드 {len(cards):,}장)", flush=True)
    boxes = find_boxes(cards, data, out / "boxes.csv", detector)

    print("[2/2] 찾은 사진으로 AI 판정", flush=True)
    model = model or match_clip.LazyImageModel(args.backend)
    yolo = {}
    for split in args.splits:
        group = [c for c in cards if c["split"] == split]
        if not group:
            continue
        bx = [tuple(int(boxes[c["card_id"]][k]) for k in ("x1", "y1", "x2", "y2")) for c in group]
        feat_ids = [f"{c['card_id']}|{','.join(map(str, b))}" for c, b in zip(group, bx)]  # 상자가 바뀌면 다시 계산
        feats = univfd.embed(f"yolo-{split}", feat_ids,
                             lambda k, group=group, bx=bx: univfd.open_rgb(data / "cards" / group[k]["card_path"], bx[k]),
                             model, out / "features", args.batch)
        yolo.update(zip((c["card_id"] for c in group), head.predict_proba(univfd.l2(feats))[:, 1]))
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "id", "split", "score"])
        writer.writerows(["yolo", c["card_id"], c["split"], f"{yolo[c['card_id']]:.6f}"] for c in cards)

    other = {}  # 비교: univfd.py 점수 (카드 전체, 정답 위치로 자른 사진)
    if (data / "univfd" / "scores.csv").exists():
        with open(data / "univfd" / "scores.csv", newline="", encoding="utf-8") as f:
            other = {(r["input"], r["id"]): float(r["score"]) for r in csv.DictReader(f) if r["input"] in ("card", "crop")}

    def acc(sel, score_of):
        scores = [score_of(c["card_id"]) for c in sel]
        if any(s is None for s in scores):
            return float("nan")
        return score_cards.summarize([(c["card_id"], s, {"is_ai": int(c["is_ai"])}) for c, s in zip(sel, scores)], THRESHOLD)

    summary = []
    for split in [*[s for s in args.splits if any(c["split"] == s for c in cards)], "전체"]:
        for template in [*TEMPLATES, "전체"]:
            sel = [c for c in cards if split in ("전체", c["split"]) and template in ("전체", c["template"])]
            if not sel:
                continue
            found = [float(boxes[c["card_id"]]["iou"]) for c in sel if boxes[c["card_id"]]["found"] == "1"]
            m = acc(sel, yolo.get)
            card, crop = (acc(sel, lambda i, k=k: other.get((k, i))) for k in ("card", "crop"))
            summary.append({"split": split, "template": template, "n": len(sel), "found": f"{len(found) / len(sel):.4f}",
                            "mean_iou": f"{np.mean(found):.4f}" if found else "",
                            "acc_card": f"{card['acc']:.4f}" if isinstance(card, dict) else "",
                            "acc_crop": f"{crop['acc']:.4f}" if isinstance(crop, dict) else "",
                            "acc_yolo": f"{m['acc']:.4f}", "auc_yolo": f"{m['auc']:.4f}",
                            "real_yolo": f"{m['real_acc']:.4f}", "ai_yolo": f"{m['ai_acc']:.4f}"})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)

    print("\nsplit / 템플릿: 찾은 비율, IoU | 정확도: 카드 전체 / 정답 위치로 자름 / YOLO로 자름")
    for r in summary:
        print(f"  {r['split']:<16} {r['template']:<11} n={r['n']:>5}: 찾음 {float(r['found']):.1%}, IoU {r['mean_iou'] or '-':>6}"
              f" | {r['acc_card'] or '-'} / {r['acc_crop'] or '-'} / {r['acc_yolo']}")
    print(f"→ {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
