"""commfor_multicrop.py 시험 (Exp 6: 무늬가 많은 조각 여러 개의 평균). 실행: python -m pytest -q results"""
import csv
import io
import json
import math

import numpy as np
import pytest
from PIL import Image

import commfor_multicrop as cm
import commfor_texture as ct


def flat(w, h, value=128.0):
    return np.full((h, w), value, dtype=np.float32)


def add_noise(gray, left, top, size=256, seed=0):
    rng = np.random.default_rng(seed)
    gray[top:top + size, left:left + size] = rng.uniform(0, 255, (size, size)).astype(np.float32)
    return gray


def boxes(picks):
    return [(p["left"], p["top"]) for p in picks]


def test_overlap_is_the_shared_share_of_one_crop():
    assert cm.overlap((0, 0), (0, 0)) == 1.0
    assert cm.overlap((0, 0), (128, 0)) == 0.5
    assert cm.overlap((0, 0), (256, 0)) == 0.0
    assert cm.overlap((10, 20), (74, 84)) == pytest.approx((192 / 256) ** 2)


def test_first_crop_is_exactly_the_exp5_crop():
    gray = add_noise(flat(1024, 1024), 493, 301)
    assert boxes(cm.pick_crops(gray))[0] == ct.texture_box(gray)


def test_crops_spread_over_detailed_regions_and_overlap_at_most_half():
    # 가운데 60%(시작 205~563)의 네 구석에만 무늬가 있으면 그 넷을 먼저 고르고, 다섯 개 모두 서로 절반 넘게 겹치지 않는다
    gray = flat(1024, 1024)
    corners = [(205, 205), (563, 205), (205, 563), (563, 563)]
    for k, (left, top) in enumerate(corners):
        add_noise(gray, left, top, seed=k)
    picks = boxes(cm.pick_crops(gray))
    assert len(picks) == cm.K == 5
    assert set(picks[:4]) == set(corners)
    assert all(cm.overlap(a, b) <= cm.MAX_OVERLAP for i, a in enumerate(picks) for b in picks[i + 1:])
    assert all(205 <= left <= 563 and 205 <= top <= 563 for left, top in picks)  # 가운데 60% 밖으로 안 나감


def test_fills_up_to_five_with_the_next_best_when_crops_cannot_spread():
    # 세로 330은 가운데 고정, 가로는 120~224 안에서만 움직여 어느 두 조각도 절반 넘게 겹친다
    # → 겹침 규칙을 못 지켜도 무늬 순서(같으면 가운데에 가까운 순서)대로 5개를 채운다
    picks = boxes(cm.pick_crops(flat(600, 330)))
    assert picks == [(172, 37), (168, 37), (184, 37), (152, 37), (200, 37)]


def test_ai_and_real_photo_sizes_get_the_same_number_of_crops():
    # 시험 세트 2~5: AI 사진 1024×1024, 진짜 사진 1024×576 — 조각 수가 같아야 크기로 맞히는 꼼수가 안 생긴다
    assert len(cm.pick_crops(flat(1024, 1024))) == len(cm.pick_crops(flat(1024, 576))) == 5


def test_small_photo_uses_only_the_positions_it_has():
    # 400×400은 두 축 모두 가운데 고정 → 조각이 1개뿐 (Exp 5와 같음)
    assert boxes(cm.pick_crops(flat(400, 400))) == [(72, 72)]


def test_too_small_photo_is_skipped_like_exp5():
    assert cm.pick_crops(flat(300, 200)) is None


def test_logit_round_trip_from_exp5_score():
    for z in (-15.0, -8.1, 0.0, 3.2, 17.0):
        assert cm.to_logit(cm.sigmoid(z)) == pytest.approx(z, abs=1e-6)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class FakeDetector:
    """로짓 = 조각 밝기 평균에 따라 -5~5 (가짜 모델). 몇 번 불렸는지 센다."""

    def __init__(self):
        self.calls = 0

    def logit_normalized(self, img):
        self.calls += 1
        return float(np.asarray(img.convert("L"), dtype=np.float64).mean() / 255.0 * 10 - 5)


def crop_logit(det, rgb, left, top):
    with Image.open(io.BytesIO(ct.crop_jpeg(rgb, left, top))) as crop:
        return det.logit_normalized(crop.convert("RGB"))


def make_data(tmp_path):
    """600×400 사진 (가로로 밝기가 변해서 조각마다 점수가 다름) + Exp 5 점수 파일."""
    data = tmp_path / "data"
    rows, exp5 = [], []
    for k, (split, label, base) in enumerate([("validation", 0, 30), ("validation", 1, 120),
                                               ("test1_nyt_mj", 0, 50), ("test1_nyt_mj", 1, 140),
                                               ("train", 1, 10)]):
        arr = np.zeros((400, 600, 3), dtype=np.uint8)
        arr[:] = (base + np.arange(600) * 0.15).astype(np.uint8)[None, :, None]
        rel = f"images/{split}/{k}.png"
        (data / "ai_photos" / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(data / "ai_photos" / rel)
        image_id = f"{split}-{k:05d}"
        rows.append({"image_id": image_id, "split": split, "label": label, "image_path": rel,
                     "normalized_path": f"normalized/{split}/{k}.jpg"})
        rgb = Image.fromarray(arr)
        found = ct.search(np.asarray(rgb.convert("L"), dtype=np.float32))
        exp5.append({"image_id": image_id, "split": split, "label": label, "left": found["left"],
                     "top": found["top"], "moved": found["moved"], "texture": found["texture"],
                     "center_texture": found["center_texture"],
                     "score": f"{cm.sigmoid(crop_logit(FakeDetector(), rgb, found['left'], found['top'])):.12g}"})
    write(data / "ai_photos" / "ai_photos.csv", rows)
    write(tmp_path / "exp5_scores.csv", [r for r in exp5 if r["split"] != "train"])
    return data


def run_score(tmp_path, data, det, extra=()):
    out = tmp_path / "scores.csv"
    args = ["score", "--data", str(data), "--out", str(out), "--exp5", str(tmp_path / "exp5_scores.csv"),
            "--parity", "2", *extra]
    assert cm.main(args, detector=det) == 0
    return out


def test_score_averages_five_crop_logits_and_reuses_the_exp5_score(tmp_path):
    data = make_data(tmp_path)
    det = FakeDetector()
    out = run_score(tmp_path, data, det)
    got = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["image_id"] for r in got] == ["validation-00000", "validation-00001",
                                            "test1_nyt_mj-00002", "test1_nyt_mj-00003"]  # train은 뺌
    assert det.calls == 2 + 4 * 4  # 첫 조각은 Exp 5 점수를 다시 쓰고(확인용 2장만 다시 계산), 나머지 4개씩
    r = got[1]
    rgb = Image.open(data / "ai_photos" / "images/validation/1.png").convert("RGB")
    picks = cm.pick_crops(np.asarray(rgb.convert("L"), dtype=np.float32))
    want = [crop_logit(FakeDetector(), rgb, p["left"], p["top"]) for p in picks]
    assert r["n_crops"] == "5"
    assert [int(x) for x in r["lefts"].split(";")] == [p["left"] for p in picks]
    assert [float(x) for x in r["logits"].split(";")] == pytest.approx(want, abs=1e-6)
    assert float(r["mean_logit"]) == pytest.approx(sum(want) / 5, abs=1e-6)
    assert float(r["score"]) == pytest.approx(cm.sigmoid(sum(want) / 5), rel=1e-9)
    parity = json.loads((tmp_path / "scores_parity.json").read_text(encoding="utf-8"))
    assert parity["images"] == 2 and parity["max_abs_logit_diff"] < 1e-6


def test_score_resumes_without_recomputing(tmp_path):
    data = make_data(tmp_path)
    det = FakeDetector()
    run_score(tmp_path, data, det)
    calls = det.calls
    out = run_score(tmp_path, data, det)
    assert det.calls == calls + 2  # 확인용 2장만
    assert len(list(csv.DictReader(open(out, encoding="utf-8")))) == 4


def test_part_started_after_another_wrote_only_the_header_does_not_add_a_second_header(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "scores.csv"
    out.write_text(",".join(cm.FIELDS) + "\n", encoding="utf-8")  # 다른 코어가 머리줄만 쓴 상태
    run_score(tmp_path, data, FakeDetector(), ["--part", "1/2"])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines.count(",".join(cm.FIELDS)) == 1 and len(lines) == 3


def test_score_can_be_split_into_parts_that_share_one_file(tmp_path):
    data = make_data(tmp_path)
    out = run_score(tmp_path, data, FakeDetector(), ["--part", "1/2"])
    assert [r["image_id"] for r in csv.DictReader(open(out, encoding="utf-8"))] == ["validation-00001",
                                                                                    "test1_nyt_mj-00003"]
    run_score(tmp_path, data, FakeDetector(), ["--part", "0/2"])
    ids = [r["image_id"] for r in csv.DictReader(open(out, encoding="utf-8"))]
    assert len(ids) == len(set(ids)) == 4


def test_score_stops_when_the_model_does_not_match_exp5(tmp_path):
    data = make_data(tmp_path)

    class Wrong(FakeDetector):
        def logit_normalized(self, img):
            return 9.0

    with pytest.raises(SystemExit, match="Exp 5"):
        run_score(tmp_path, data, Wrong())


def test_score_stops_when_the_first_crop_is_not_the_exp5_crop(tmp_path):
    data = make_data(tmp_path)
    path = tmp_path / "exp5_scores.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows[3]["left"] = str(int(rows[3]["left"]) + 16)
    write(path, rows)
    with pytest.raises(SystemExit, match="Exp 5"):
        run_score(tmp_path, data, FakeDetector(), ["--parity", "0"])


def test_threshold_picks_on_validation_only(tmp_path):
    scores = tmp_path / "scores.csv"

    def row(image_id, split, label, s, n=5):
        return {"image_id": image_id, "split": split, "label": label, "n_crops": n, "lefts": "0", "tops": "0",
                "textures": "1", "logits": "0", "mean_logit": f"{cm.to_logit(s):.9f}", "score": s}

    rows = [row(f"validation-{i:05d}", "validation", lab, s, n)
            for i, (lab, s, n) in enumerate([(0, 0.001, 5), (0, 0.002, 1), (1, 0.004, 5), (1, 0.009, 5)])]
    rows += [row(f"test1_nyt_mj-{i:05d}", "test1_nyt_mj", lab, s)
             for i, (lab, s) in enumerate([(0, 0.0039), (1, 0.004), (1, 0.02)])]
    write(scores, rows)
    preds, info = tmp_path / "preds.csv", tmp_path / "info.json"
    assert cm.main(["threshold", "--scores", str(scores), "--preds", str(preds), "--info", str(info)]) == 0
    got = {r["image_id"]: r for r in csv.DictReader(open(preds, encoding="utf-8"))}
    assert list(next(iter(got.values()))) == ["image_id", "pred", "score"] and len(got) == 3
    assert [got[f"test1_nyt_mj-{i:05d}"]["pred"] for i in range(3)] == ["0", "1", "1"]  # 기준값 0.004
    meta = json.loads(info.read_text(encoding="utf-8"))
    assert meta["threshold"] == 0.004 and meta["val_images"] == 4 and meta["test_images"] == 3
    assert meta["crops"] == 5 and meta["val_full_crops_share"] == 0.75 and meta["test_full_crops_share"] == 1.0
    assert math.isclose(meta["val_accuracy"], 1.0)


def test_predictions_by_count_average_the_first_k_crops_and_pick_each_threshold_on_validation():
    # 조각 수별 분석 (결과를 본 뒤의 분석): 앞에서부터 k개 로짓 평균, 기준값은 k마다 validation에서 다시 고름
    def row(image_id, split, label, logits):
        return {"image_id": image_id, "split": split, "label": str(label), "n_crops": str(len(logits)),
                "logits": ";".join(str(z) for z in logits)}

    rows = [row("v0", "validation", 0, [-6, 2, 2]), row("v1", "validation", 0, [-5, -5, -5]),
            row("v2", "validation", 1, [-1, -1, -1]), row("v3", "validation", 1, [1, -9, -9]),
            row("t0", "test1_nyt_mj", 0, [-4, 4, 4]), row("t1", "test1_nyt_mj", 1, [0])]  # t1은 조각 1개뿐
    got = cm.predictions_by_count(rows, max_k=3)
    assert list(got) == [1, 2, 3]
    assert got[1]["threshold"] == pytest.approx(cm.sigmoid(-1))   # 1개: v2·v3만 AI → 기준값은 둘 중 작은 점수
    assert got[1]["preds"] == {"t0": 0, "t1": 1} and got[1]["labels"] == {"t0": 0, "t1": 1}
    assert got[2]["preds"]["t0"] == 1                              # 2개 평균이면 t0(0)이 AI 쪽으로 올라감
    assert got[3]["preds"]["t1"] == 1                              # 조각이 적은 사진은 있는 만큼만 평균
    assert set(got[3]) == {"threshold", "preds", "labels"}
