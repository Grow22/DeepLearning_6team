"""yolo_crop.py 시험 (진짜 YOLO·CLIP 대신 가짜 탐지기·가짜 모델로). 실행: python -m pytest -q results"""
import csv
import pickle

import numpy as np
import pytest
from PIL import Image

import univfd as uf
import yolo_crop as yc


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class ColorModel:
    """사진 묶음 → 채널별 평균을 768칸으로 늘린 특징. 몇 장 계산했는지 센다."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += len(x)
        return np.tile(x.mean(axis=(2, 3)), (1, 256))


class FakeDetector:
    """짝수 번째 카드에서는 그림 하나(레터박스 좌표 box)를 찾고, 홀수 번째에서는 글만 찾는다."""

    def __init__(self, box):
        self.calls, self.box = 0, box

    def __call__(self, x):
        assert x.shape == (1, 3, 1024, 1024)
        out = np.zeros((1, 300, 6), np.float32)
        out[0, 0] = [0, 0, 50, 50, 0.9, 1]  # 글
        if self.calls % 2 == 0:
            out[0, 1] = [*self.box, 0.8, 3]  # 그림
        self.calls += 1
        return out


def test_letterbox_keeps_ratio_and_centers():
    x, scale, px, py = yc.letterbox(Image.new("RGB", (1080, 1350), (255, 0, 0)))
    assert x.shape == (1, 3, 1024, 1024) and x.dtype == np.float32
    assert scale == pytest.approx(1024 / 1350) and (px, py) == (102, 0)
    assert x[0, 0, 512, 0] == pytest.approx(114 / 255)  # 왼쪽 여백은 회색
    assert x[0, 0, 512, 512] == pytest.approx(1.0)  # 가운데는 사진(빨강)


def test_to_card_box_maps_back_and_clips():
    s = 1024 / 1350
    assert yc.to_card_box([102 + 100 * s, 200 * s, 102 + 500 * s, 600 * s], s, 102, 0, (1080, 1350)) == (100, 200, 500, 600)
    assert yc.to_card_box([0, 0, 1024, 1024], s, 102, 0, (1080, 1350)) == (0, 0, 1080, 1350)  # 여백까지 잡으면 카드 안으로


def test_pick_figure_takes_the_most_confident_figure():
    out = np.array([[0, 0, 10, 10, 0.95, 1],   # 글
                    [0, 0, 20, 20, 0.60, 3],   # 그림
                    [5, 5, 30, 30, 0.80, 3],   # 그림 (가장 확신)
                    [1, 1, 2, 2, 0.10, 3]], np.float32)  # 확신이 너무 낮은 그림
    best = yc.pick_figure(out)
    assert best is not None and best[4] == pytest.approx(0.80) and list(best[:4]) == [5, 5, 30, 30]
    assert yc.pick_figure(out[[0, 3]]) is None


@pytest.mark.parametrize("a, b, want", [((0, 0, 10, 10), (0, 0, 10, 10), 1.0), ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),
                                        ((0, 0, 10, 10), (5, 0, 15, 10), 1 / 3)])
def test_iou(a, b, want):
    assert yc.iou(a, b) == pytest.approx(want)


def make_data(tmp_path):
    """카드 6장 (AI 카드는 붉게, 진짜 카드는 푸르게) + univfd.py가 남겨 두는 분류기."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d, rng, cards = tmp_path / "data", np.random.default_rng(0), []
    (d / "cards" / "cards" / "test1_nyt_mj").mkdir(parents=True)
    for i in range(6):
        is_ai = int(i < 3)
        arr = np.clip(rng.normal((200, 60, 60) if is_ai else (60, 60, 200), 20, size=(135, 108, 3)), 0, 255)
        path = f"cards/test1_nyt_mj/{i}.jpg"
        Image.fromarray(arr.astype(np.uint8)).save(d / "cards" / path)
        cards.append({"card_id": f"card-{i}", "split": "test1_nyt_mj", "cross_item_id": f"x{i}", "is_ai": is_ai,
                      "template": "photo_top", "card_path": path, "box_x1": 0, "box_y1": 0, "box_x2": 108, "box_y2": 80})
    write_csv(d / "cards" / "cards.csv", list(cards[0]), cards)
    model = ColorModel()
    x = np.concatenate([model(uf.preprocess(uf.open_rgb(d / "cards" / c["card_path"]))[None]) for c in cards])
    clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(uf.l2(x), [c["is_ai"] for c in cards])
    (d / "univfd").mkdir()
    (d / "univfd" / "head.pkl").write_bytes(pickle.dumps(clf))
    return d


def test_main_finds_boxes_falls_back_to_the_whole_card_and_resumes(tmp_path):
    d, out = make_data(tmp_path), tmp_path / "out"
    s = 1024 / 135  # 108x135 카드 → 레터박스 배율
    px = (1024 - round(108 * s)) // 2
    detector, model = FakeDetector([px, 0, px + 108 * s, 80 * s]), ColorModel()
    assert yc.main(["--data", str(d), "--out", str(out), "--splits", "test1_nyt_mj"], detector=detector, model=model) == 0
    with open(out / "boxes.csv", newline="", encoding="utf-8") as f:
        boxes = {r["card_id"]: r for r in csv.DictReader(f)}
    assert detector.calls == 6 and len(boxes) == 6
    found = [b for b in boxes.values() if b["found"] == "1"]
    assert len(found) == 3 and all(float(b["iou"]) > 0.95 for b in found)  # 찾은 상자는 실제 위치와 거의 같음
    missed = [b for b in boxes.values() if b["found"] == "0"]
    assert all((b["x1"], b["y1"], b["x2"], b["y2"]) == ("0", "0", "108", "135") for b in missed)  # 못 찾으면 카드 전체
    with open(out / "scores.csv", newline="", encoding="utf-8") as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 6 and {r["input"] for r in scores} == {"yolo"} and model.calls == 6
    yc.main(["--data", str(d), "--out", str(out), "--splits", "test1_nyt_mj"], detector=detector, model=model)
    assert detector.calls == 6 and model.calls == 6  # 다시 실행하면 찾은 상자와 특징을 그대로 씀


def test_main_needs_univfd_results_first(tmp_path):
    d = make_data(tmp_path)
    (d / "univfd" / "head.pkl").unlink()
    with pytest.raises(SystemExit, match="univfd.py"):
        yc.main(["--data", str(d), "--out", str(tmp_path / "out")], detector=FakeDetector([0, 0, 1, 1]), model=ColorModel())
