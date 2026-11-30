"""univfd_normalized.py 시험 (진짜 CLIP 대신 사진 평균색을 특징으로 쓰는 가짜 모델로). 실행: python -m pytest -q results"""
import csv
import json

import numpy as np
from PIL import Image

import univfd as uf
import univfd_normalized as un


class ColorModel:
    """사진 묶음 → 채널별 평균을 768칸으로 늘린 특징. 몇 장 계산했는지 센다."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += len(x)
        return np.tile(x.mean(axis=(2, 3)), (1, 256))


def test_pick_threshold_takes_the_best_accuracy_closest_to_half():
    # 0.21~0.30이면 다 맞힌다 → 그중 0.5에 가장 가까운 0.30
    assert un.pick_threshold(np.array([0, 0, 1, 1]), np.array([0.10, 0.20, 0.30, 0.90])) == (0.30, 1.0)
    # 0.5에서도 다 맞히면 0.5를 그대로 쓴다
    assert un.pick_threshold(np.array([0, 1]), np.array([0.2, 0.8])) == (0.5, 1.0)


def make_data(tmp_path):
    """split마다 사진 4장 (AI 2장은 붉게, 진짜 2장은 푸르게). train 사진 하나는 정규화 사진이 없다."""
    d, rng, rows = tmp_path / "data", np.random.default_rng(0), []
    for split in ["train", "validation", *uf.TEST_SPLITS]:
        (d / "ai_photos" / "normalized" / split).mkdir(parents=True)
        for i in range(4):
            label = int(i < 2)
            arr = np.clip(rng.normal((200, 60, 60) if label else (60, 60, 200), 20, size=(64, 64, 3)), 0, 255)
            norm = f"normalized/{split}/{i}.jpg"
            missing = split == "train" and i == 3
            if not missing:
                Image.fromarray(arr.astype(np.uint8)).save(d / "ai_photos" / norm)
            rows.append({"image_id": f"{split}-{i:05d}", "split": split, "label": label, "image_path": f"images/{split}/{i}.jpg",
                         "normalized_path": "" if missing else norm})
    with open(d / "ai_photos" / "ai_photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return d


def test_main_trains_on_normalized_photos_and_resumes(tmp_path):
    d, out, model = make_data(tmp_path), tmp_path / "out", ColorModel()
    assert un.main(["--data", str(d), "--out", str(out)], model=model) == 0
    assert model.calls == 3 + 4 + 4 * len(uf.TEST_SPLITS)  # 정규화 사진이 없는 train 1장은 뺀다
    with open(out / "scores.csv", newline="", encoding="utf-8") as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 4 * len(uf.TEST_SPLITS) and {r["split"] for r in scores} == set(uf.TEST_SPLITS)
    head = json.loads((out / "head.json").read_text(encoding="utf-8"))
    assert head["train"] == 3 and head["validation"] == 4 and 0 < head["threshold"] < 1
    t = head["threshold"]
    assert all((float(r["score"]) >= t) == r["image_id"].endswith(("00000", "00001")) for r in scores)  # 붉은 사진만 AI
    un.main(["--data", str(d), "--out", str(out)], model=model)
    assert model.calls == 3 + 4 + 4 * len(uf.TEST_SPLITS)  # 다시 실행하면 저장해 둔 특징을 씀
