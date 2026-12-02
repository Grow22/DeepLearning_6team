"""commfor_norm.py 시험. 실행: python -m pytest -q results"""
import csv
import hashlib
import json
import zipfile

import pytest

import commfor_norm as cn


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_pack_puts_validation_and_test_photos_with_checksums(tmp_path):
    data = tmp_path / "data"
    rows = []
    for split, n in (("train", 2), ("validation", 3), ("test1_nyt_mj", 2)):
        for i in range(n):
            norm = "" if (split == "validation" and i == 2) else f"normalized/{split}/{i}.jpg"  # 정규화 사진이 없는 것은 뺌
            rows.append({"image_id": f"{split}-{i:05d}", "split": split, "label": i % 2, "image_path": f"images/{split}/{i}.jpg",
                         "normalized_path": norm})
            if norm:
                (data / "ai_photos" / norm).parent.mkdir(parents=True, exist_ok=True)
                (data / "ai_photos" / norm).write_bytes(f"jpeg {split} {i}".encode())
    write(data / "ai_photos" / "ai_photos.csv", rows)
    out = tmp_path / "commfor_input.zip"
    assert cn.main(["pack", "--data", str(data), "--zip", str(out)]) == 0
    with zipfile.ZipFile(out) as z:
        listed = list(csv.DictReader(z.read("commfor_input/images.csv").decode("utf-8").splitlines()))
        assert [r["image_id"] for r in listed] == ["validation-00000", "validation-00001", "test1_nyt_mj-00000",
                                                   "test1_nyt_mj-00001"]
        for r in listed:
            blob = z.read(f"commfor_input/{r['path']}")
            assert hashlib.sha1(blob).hexdigest() == r["sha1"] and r["label"] in ("0", "1")


def test_best_threshold_follows_yumin_rule():
    # 후보는 점수 값들, score >= t면 AI. 정확도가 같으면 먼저 나온(작은) 값
    assert cn.best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 0.3
    assert cn.best_threshold([0, 1, 1], [0.1, 0.5, 0.6]) == 0.5
    assert cn.best_threshold([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]) == 0.2  # 0.2와 0.4가 둘 다 75%면 작은 값


def test_threshold_picks_on_validation_and_writes_test_predictions(tmp_path):
    scores = tmp_path / "scores.csv"
    rows = [{"image_id": f"validation-{i:05d}", "split": "validation", "label": lab, "score": s}
            for i, (lab, s) in enumerate([(0, 0.001), (0, 0.002), (1, 0.004), (1, 0.009)])]
    rows += [{"image_id": f"test1_nyt_mj-{i:05d}", "split": "test1_nyt_mj", "label": lab, "score": s}
             for i, (lab, s) in enumerate([(0, 0.0039), (1, 0.004), (1, 0.02)])]  # 기준값과 같은 점수는 AI
    write(scores, rows)
    reference = tmp_path / "yumin.csv"  # 팀원 시험 점수 (6자리 반올림)
    write(reference, [{"image_id": r["image_id"], "pred": 0, "score": round(r["score"], 6)} for r in rows[4:]])
    preds, info = tmp_path / "preds.csv", tmp_path / "info.json"
    assert cn.main(["threshold", "--scores", str(scores), "--reference", str(reference), "--preds", str(preds),
                    "--info", str(info)]) == 0
    got = {r["image_id"]: r for r in csv.DictReader(open(preds, encoding="utf-8"))}
    assert list(next(iter(got.values()))) == ["image_id", "pred", "score"] and len(got) == 3  # 시험 사진만
    assert [got[f"test1_nyt_mj-{i:05d}"]["pred"] for i in range(3)] == ["0", "1", "1"]  # 기준값 0.004
    meta = json.loads(info.read_text(encoding="utf-8"))
    assert meta["threshold"] == pytest.approx(0.004) and meta["val_accuracy"] == 1.0
    assert meta["reference_max_abs_diff"] < 1e-6 and meta["test_images"] == 3


def test_threshold_refuses_scores_that_differ_from_the_reference(tmp_path):
    scores = tmp_path / "scores.csv"
    write(scores, [{"image_id": "validation-00000", "split": "validation", "label": 0, "score": 0.1},
                   {"image_id": "validation-00001", "split": "validation", "label": 1, "score": 0.9},
                   {"image_id": "test1_nyt_mj-00000", "split": "test1_nyt_mj", "label": 1, "score": 0.5}])
    reference = tmp_path / "yumin.csv"
    write(reference, [{"image_id": "test1_nyt_mj-00000", "pred": 1, "score": 0.7}])
    with pytest.raises(SystemExit, match="팀원"):
        cn.main(["threshold", "--scores", str(scores), "--reference", str(reference), "--preds", str(tmp_path / "p.csv"),
                 "--info", str(tmp_path / "i.json")])
