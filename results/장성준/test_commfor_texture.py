"""commfor_texture.py 시험 (Exp 5: 무늬가 가장 많은 조각). 실행: python -m pytest -q results"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import commfor_texture as ct

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data_preparation" / "ai_photos"))
import prepare_ai_photos  # noqa: E402  (Exp 4 정규화: 가운데 256×256 + JPEG 95)


def flat(w, h, value=128.0):
    return np.full((h, w), value, dtype=np.float32)


def add_noise(gray, left, top, width, height, seed=0):
    rng = np.random.default_rng(seed)
    gray[top:top + height, left:left + width] = rng.uniform(0, 255, (height, width)).astype(np.float32)
    return gray


def test_picks_the_detailed_region_inside_the_search_area():
    gray = add_noise(flat(1024, 1024), 493, 301, 256, 256)  # 가운데 60% 안 (시작 205~563)
    left, top = ct.texture_box(gray)
    assert abs(left - 493) < ct.STRIDE and abs(top - 301) < ct.STRIDE


def test_never_reaches_the_borders_where_logos_are():
    # 왼쪽 아래 구석(BBC 로고 자리)에만 무늬가 있어도 가운데 60% 밖으로는 안 나간다
    gray = add_noise(flat(1024, 576), 10, 500, 300, 70)
    left, top = ct.texture_box(gray)
    assert round(1024 * 0.2) <= left <= 1024 - round(1024 * 0.2) - 256
    assert round(576 * 0.2) <= top and top + 256 <= 576 - round(576 * 0.2)
    assert top + 256 <= 500  # 로고 줄과 겹치지 않음


def test_short_axis_stays_centered_like_exp4():
    # 세로 330의 60%(198)는 256보다 좁아서 세로는 Exp 4처럼 가운데, 가로만 움직인다
    gray = add_noise(flat(600, 330), 330, 0, 200, 60)
    left, top = ct.texture_box(gray)
    assert top == (330 - 256) // 2
    assert round(600 * 0.2) <= left <= 600 - round(600 * 0.2) - 256


def test_flat_photo_gives_exactly_the_exp4_center_crop():
    assert ct.texture_box(flat(1100, 619)) == ((1100 - 256) // 2, (619 - 256) // 2)


def test_too_small_photo_is_skipped_like_exp4():
    assert ct.texture_box(flat(300, 200)) is None


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_crop_is_saved_exactly_like_exp4_normalization(tmp_path):
    # 무늬가 정확히 가운데 256×256에만 있으면 가운데가 뽑히고, 저장한 JPEG가 Exp 4 정규화 파일과 바이트까지 같아야 한다
    rgb = np.full((500, 900, 3), (200, 90, 30), dtype=np.uint8)
    left, top = (900 - 256) // 2, (500 - 256) // 2
    rgb[top:top + 256, left:left + 256] = np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    data = png_bytes(Image.fromarray(rgb))
    jpeg, box = ct.texture_crop(Image.open(io.BytesIO(data)))
    assert box == ((900 - 256) // 2, (500 - 256) // 2)
    target = tmp_path / "exp4.jpg"
    assert prepare_ai_photos.normalize_image(data, target)
    assert jpeg == target.read_bytes()


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class FakeDetector:
    """점수 = 조각 밝기 평균 / 255 (가짜 모델). 몇 번 불렸는지 센다."""

    def __init__(self):
        self.calls = 0

    def score_normalized(self, img):
        self.calls += 1
        return float(np.asarray(img.convert("L"), dtype=np.float64).mean() / 255.0)


def make_data(tmp_path):
    data = tmp_path / "data"
    rows, ref = [], []
    for k, (split, label, value) in enumerate([("validation", 0, 40), ("validation", 1, 200),
                                                ("test1_nyt_mj", 0, 60), ("test1_nyt_mj", 1, 220),
                                                ("train", 1, 10)]):
        rel = f"images/{split}/{k}.png"
        (data / "ai_photos" / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (600, 400), (value, value, value)).save(data / "ai_photos" / rel)
        norm = f"normalized/{split}/{k}.jpg"
        (data / "ai_photos" / norm).parent.mkdir(parents=True, exist_ok=True)
        assert prepare_ai_photos.normalize_image((data / "ai_photos" / rel).read_bytes(), data / "ai_photos" / norm)
        image_id = f"{split}-{k:05d}"
        rows.append({"image_id": image_id, "split": split, "label": label, "image_path": rel, "normalized_path": norm})
        ref.append({"image_id": image_id, "split": split, "label": label,
                    "score": FakeDetector().score_normalized(Image.open(data / "ai_photos" / norm))})
    write(data / "ai_photos" / "ai_photos.csv", rows)
    write(tmp_path / "exp4_scores.csv", ref)
    return data


def test_score_writes_crop_and_score_and_resumes(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "scores.csv"
    det = FakeDetector()
    args = ["score", "--data", str(data), "--out", str(out), "--reference", str(tmp_path / "exp4_scores.csv"),
            "--parity", "2"]
    assert ct.main(args, detector=det) == 0
    got = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["image_id"] for r in got] == ["validation-00000", "validation-00001",
                                            "test1_nyt_mj-00002", "test1_nyt_mj-00003"]  # train은 뺌
    assert {r["moved"] for r in got} == {"0"}  # 단색 사진은 가운데 그대로
    assert [r["left"] for r in got] == [str((600 - 256) // 2)] * 4
    assert float(got[0]["score"]) == pytest.approx(40 / 255, abs=0.01)
    calls = det.calls
    assert ct.main(args, detector=det) == 0  # 다시 실행하면 이어서 (새로 계산하는 사진 없음, 확인용 2장만)
    assert det.calls == calls + 2
    assert len(list(csv.DictReader(open(out, encoding="utf-8")))) == 4


def test_score_can_be_split_into_parts_that_share_one_file(tmp_path):
    # CPU 코어마다 하나씩 나눠 돌려도 같은 파일에 겹치지 않고 모인다
    data = make_data(tmp_path)
    out = tmp_path / "scores.csv"
    base = ["score", "--data", str(data), "--out", str(out), "--reference", str(tmp_path / "exp4_scores.csv"),
            "--parity", "1"]
    assert ct.main(base + ["--part", "1/2"], detector=FakeDetector()) == 0
    assert [r["image_id"] for r in csv.DictReader(open(out, encoding="utf-8"))] == ["validation-00001", "test1_nyt_mj-00003"]
    assert ct.main(base + ["--part", "0/2"], detector=FakeDetector()) == 0
    ids = [r["image_id"] for r in csv.DictReader(open(out, encoding="utf-8"))]
    assert sorted(ids) == sorted(["validation-00000", "validation-00001", "test1_nyt_mj-00002", "test1_nyt_mj-00003"])
    assert len(ids) == len(set(ids)) == 4


def test_score_stops_when_the_model_does_not_match_exp4(tmp_path):
    data = make_data(tmp_path)

    class Wrong(FakeDetector):
        def score_normalized(self, img):
            return 0.5

    with pytest.raises(SystemExit, match="Exp 4"):
        ct.main(["score", "--data", str(data), "--out", str(tmp_path / "s.csv"),
                 "--reference", str(tmp_path / "exp4_scores.csv"), "--parity", "2"], detector=Wrong())


def test_threshold_picks_on_validation_only(tmp_path):
    scores = tmp_path / "scores.csv"
    rows = [{"image_id": f"validation-{i:05d}", "split": "validation", "label": lab, "left": 0, "top": 0,
             "moved": 0, "texture": 1.0, "center_texture": 1.0, "score": s}
            for i, (lab, s) in enumerate([(0, 0.001), (0, 0.002), (1, 0.004), (1, 0.009)])]
    rows += [{"image_id": f"test1_nyt_mj-{i:05d}", "split": "test1_nyt_mj", "label": lab, "left": 0, "top": 0,
              "moved": 1, "texture": 2.0, "center_texture": 1.0, "score": s}
             for i, (lab, s) in enumerate([(0, 0.0039), (1, 0.004), (1, 0.02)])]
    write(scores, rows)
    preds, info = tmp_path / "preds.csv", tmp_path / "info.json"
    assert ct.main(["threshold", "--scores", str(scores), "--preds", str(preds), "--info", str(info)]) == 0
    got = {r["image_id"]: r for r in csv.DictReader(open(preds, encoding="utf-8"))}
    assert list(next(iter(got.values()))) == ["image_id", "pred", "score"] and len(got) == 3
    assert [got[f"test1_nyt_mj-{i:05d}"]["pred"] for i in range(3)] == ["0", "1", "1"]  # 기준값 0.004
    meta = json.loads(info.read_text(encoding="utf-8"))
    assert meta["threshold"] == 0.004 and meta["val_images"] == 4 and meta["test_images"] == 3
    assert meta["test_moved_share"] == 1.0 and meta["val_moved_share"] == 0.0
