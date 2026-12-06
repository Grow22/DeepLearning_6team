"""unified_eval.py 시험 (작은 가짜 데이터로). 실행: python -m pytest -q results"""
import csv
import json

import numpy as np
import pytest

import unified_eval as ue

SPLITS = ["test1_nyt_mj", "validation"]


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def onehot(k, dim=4):
    v = np.zeros(dim, np.float32)
    v[k] = 1.0
    return v


def fake_encoder(texts):
    """'Event k ...' → k번째 칸만 1인 특징. 같은 사건의 사진(아래 features)과만 유사도 1, 다른 사건과는 0."""
    return np.stack([onehot(int(t.split()[1])) for t in texts])


def test_load_cached_features_reads_chunks_in_order(tmp_path):
    folder = tmp_path / "norm-x"
    folder.mkdir()
    (folder / "ids.txt").write_text("a\nb\nc", encoding="utf-8")
    np.save(folder / "0000.npy", np.array([[1, 0], [0, 1]], np.float32))
    np.save(folder / "0001.npy", np.array([[1, 1]], np.float32))
    feats = ue.load_cached_features(folder)
    assert list(feats) == ["a", "b", "c"] and feats["c"].tolist() == [1, 1]
    np.save(folder / "0001.npy", np.zeros((2, 2), np.float32))  # id 수와 특징 수가 다르면 멈춤 (지우지 않음)
    with pytest.raises(SystemExit):
        ue.load_cached_features(folder)
    assert (folder / "0000.npy").exists()


def test_cosine_is_row_by_row():
    a = np.array([[1, 0], [1, 1]], np.float32)
    b = np.array([[2, 0], [-1, -1]], np.float32)
    assert ue.cosine(a, b) == pytest.approx([1.0, -1.0])


def test_context_threshold_takes_middle_of_best_range():
    cos = np.array([0.30, 0.28, 0.26, 0.20, 0.18, 0.22])
    mismatch = np.array([0, 0, 0, 1, 1, 1], bool)
    t, acc = ue.pick_context_threshold(cos, mismatch)
    assert acc == 1.0 and t == pytest.approx(0.241)  # 0.221~0.260이 모두 100%라 가운데
    t, acc = ue.pick_context_threshold(np.array([0.3, 0.1, 0.2, 0.25]), np.array([0, 0, 1, 1], bool))
    assert acc == 0.75  # 완벽히 못 가르면 가장 높은 정확도


def test_verdict_follows_pdf_flow():
    image_fake = np.array([1, 0, 0, 0, 1], bool)
    text_false = np.array([0, 1, 0, 0, 1], bool)
    mismatch = np.array([0, 0, 1, 0, 1], bool)
    # 사진·글 하나라도 걸리면 허위, 둘 다 진짜일 때만 맥락을 본다
    assert ue.verdict(image_fake, text_false, mismatch).tolist() == [True, True, True, False, True]
    assert ue.verdict(image_fake, text_false, None).tolist() == [True, True, False, False, True]


def make_data(tmp_path):
    """시험 문항 5개(종류마다 1개)와 validation 맞음 2개·안 맞음 2개(+ 기준값 고르기에 안 쓰는 TF 1개)."""
    data = tmp_path / "data"
    photos, feats = [], {}
    for split in SPLITS:
        for i in range(8):
            image_id = f"{split}-{i:05d}"
            photos.append({"image_id": image_id, "split": split, "label": int(i >= 4), "source": "x", "generator": "x",
                           "image_path": f"images/{split}/{i}.jpg", "format": "JPEG", "width": 1, "height": 1,
                           "normalized_path": f"normalized/{split}/{i}.jpg"})
            feats.setdefault(split, []).append((image_id, onehot(i % 4)))
    write(data / "ai_photos" / "ai_photos.csv", list(photos[0]), photos)
    for split, pairs in feats.items():
        folder = data / "univfd_norm" / "features" / f"norm-{split}"
        folder.mkdir(parents=True)
        (folder / "ids.txt").write_text("\n".join(k for k, _ in pairs), encoding="utf-8")
        np.save(folder / "0000.npy", np.stack([v for _, v in pairs]))

    def item(item_id, split, row, text, is_ai, text_fake, mism, kind):
        return {"item_id": item_id, "split": split, "image_path": f"images/{split}/{row}.jpg",
                "normalized_path": f"normalized/{split}/{row}.jpg", "text": text, "is_ai": is_ai,
                "text_fake": text_fake, "is_mismatch": mism, "type": kind, "label": "TRUE" if kind == "TT" else "FALSE"}
    fields = ["item_id", "split", "image_path", "normalized_path", "text", "is_ai", "text_fake", "is_mismatch", "type", "label"]
    s = "test1_nyt_mj"
    write(data / "ai_photos" / "unified_test.csv", fields, [
        item("i-TT", s, 0, "Event 0 true caption.", 0, 0, 0, "TT"),
        item("i-TTx", s, 1, "Event 2 true caption.", 0, 0, 1, "TT_x"),
        item("i-TF", s, 2, "Event 2 made-up caption.", 0, 1, 0, "TF"),
        item("i-FT", s, 4, "Event 0 true caption.", 1, 0, 0, "FT"),
        item("i-FF", s, 5, "Event 1 made-up caption.", 1, 1, 0, "FF")])
    v = "validation"
    write(data / "ai_photos" / "unified_val.csv", fields, [
        item("v1", v, 0, "Event 0 true caption.", 0, 0, 0, "TT"), item("v2", v, 1, "Event 1 true caption.", 0, 0, 0, "TT"),
        item("v3", v, 2, "Event 0 true caption.", 0, 0, 1, "TT_x"), item("v4", v, 3, "Event 1 true caption.", 0, 0, 1, "TT_x"),
        item("v5", v, 2, "Event 3 made-up caption.", 0, 1, 0, "TF")])
    # UnivFD는 AI 사진 4번(FT 문항)을 놓치고, CommFor는 잡는다
    scores = [{"image_id": f"{s}-{i:05d}", "split": s, "score": 0.3 if i == 4 else (0.9 if i >= 4 else 0.1)} for i in range(8)]
    write(data / "univfd_norm" / "scores.csv", ["image_id", "split", "score"], scores)
    (data / "univfd_norm" / "head.json").write_text(json.dumps({"threshold": 0.58}), encoding="utf-8")
    # CommFor(가운데 조각, Exp 4)는 진짜 사진 0번(TT 문항)을 AI로 잘못 보고, 무늬 조각(Exp 5)은 맞힌다
    write(tmp_path / "commfor.csv", ["image_id", "pred", "score"],
          [{"image_id": f"{s}-{i:05d}", "pred": int(i >= 4 or i == 0), "score": 0.5} for i in range(8)])
    write(data / "commfor" / "preds_commfor384_texture.csv", ["image_id", "pred", "score"],  # 기본 위치
          [{"image_id": f"{s}-{i:05d}", "pred": int(i >= 4), "score": 0.25} for i in range(8)])
    # 여러 조각 평균(Exp 6)은 AI 사진 4번(FT 문항)을 놓친다고 해 둔다 (Exp 5와 다른 열인지 보려고)
    write(data / "commfor" / "preds_commfor384_multicrop.csv", ["image_id", "pred", "score"],  # 기본 위치
          [{"image_id": f"{s}-{i:05d}", "pred": int(i >= 5), "score": 0.125} for i in range(8)])
    texts = ["Event 0 true caption.", "Event 2 true caption.", "Event 2 made-up caption.", "Event 1 made-up caption."]
    fc_fields = ["text_id", "source", "label_fake", "verdict", "p_false", "searches"]

    def fact(miss):
        return [{"text_id": ue.text_id(t), "source": "NYT", "label_fake": int("made-up" in t), "verdict": "x",
                 "p_false": 0.3 if t in miss else (0.9 if "made-up" in t else 0.1), "searches": 0} for t in texts]
    write(tmp_path / "fc.csv", fc_fields, fact(set()))
    write(tmp_path / "fc_nosearch.csv", fc_fields, fact({"Event 2 made-up caption."}))  # 검색 없이는 TF 글을 놓침
    return data


def test_main_end_to_end(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "out"
    assert ue.main(["--data", str(data), "--commfor", str(tmp_path / "commfor.csv"), "--factcheck", str(tmp_path / "fc.csv"),
                    "--factcheck-nosearch", str(tmp_path / "fc_nosearch.csv"), "--out", str(out),
                    "--context-photos", "normalized"], text_encoder=fake_encoder) == 0
    with open(out / "unified_predictions.csv", newline="", encoding="utf-8") as f:
        rows = {r["item_id"]: r for r in csv.DictReader(f)}
    assert list(next(iter(rows.values()))) == ue.PRED_FIELDS and "caption" not in (out / "unified_predictions.csv").read_text()
    got = {k: [r[e] for e in ("exp1", "exp2", "exp3", "exp4", "exp5", "exp6")] for k, r in rows.items()}
    assert got == {"i-TT": ["TRUE", "TRUE", "TRUE", "FALSE", "TRUE", "TRUE"],  # 가운데 조각만 진짜 사진을 AI로 봄
                   "i-TTx": ["TRUE", "FALSE", "FALSE", "FALSE", "FALSE", "FALSE"],  # 맥락 모듈이 있어야 잡음
                   "i-TF": ["FALSE", "FALSE", "TRUE", "FALSE", "FALSE", "FALSE"],   # 검색 없이는 놓침
                   "i-FT": ["TRUE", "TRUE", "TRUE", "FALSE", "FALSE", "TRUE"],     # UnivFD·Exp 6은 놓치고 CommFor는 잡음
                   "i-FF": ["FALSE"] * 6}
    assert rows["i-TTx"]["context"] == "MISMATCH" and rows["i-TT"]["context"] == "MATCH"
    assert rows["i-FT"]["image_univfd"] == "REAL" and rows["i-FT"]["image_commfor"] == "FAKE"
    assert rows["i-TT"]["image_commfor"] == "FAKE" and rows["i-TT"]["image_commfor_texture"] == "REAL"
    assert rows["i-TT"]["commfor_texture_score"] == "0.250000"
    assert rows["i-FT"]["image_commfor_multicrop"] == "REAL" and rows["i-FF"]["image_commfor_multicrop"] == "FAKE"
    assert rows["i-TT"]["commfor_multicrop_score"] == "0.125000"
    ctx = json.loads((out / "unified_context.json").read_text(encoding="utf-8"))
    assert ctx["val_accuracy"] == 1.0 and 0 < ctx["threshold"] <= 1 and ctx["val_items"] == 4  # TF는 빼고 고름
    assert (data / "unified_eval" / "text_features.npz").exists()  # 글 특징은 다시 쓰려고 저장
    assert ctx["photos"] == "normalized"


def test_missing_scores_stop_with_a_hint(tmp_path):
    data = make_data(tmp_path)
    write(tmp_path / "fc_nosearch.csv", ["text_id", "source", "label_fake", "verdict", "p_false", "searches"], [])
    with pytest.raises(SystemExit, match="factcheck"):
        ue.main(["--data", str(data), "--commfor", str(tmp_path / "commfor.csv"), "--factcheck", str(tmp_path / "fc.csv"),
                 "--factcheck-nosearch", str(tmp_path / "fc_nosearch.csv"), "--out", str(tmp_path / "out"),
                 "--context-photos", "normalized"], text_encoder=fake_encoder)


GRAYS = [40, 100, 160, 220]  # 사건 k의 원본 사진 = 회색 GRAYS[k] 단색


def write_original_photos(data):
    from PIL import Image
    for split in SPLITS:
        for i in range(8):
            path = data / "ai_photos" / "images" / split / f"{i}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            g = GRAYS[i % 4]
            Image.new("RGB", (300, 200), (g, g, g)).save(path, format="PNG")  # 이름은 .jpg, 내용은 손실 없는 PNG


class FakeImageModel:
    """전처리된 사진 (N, 3, 224, 224)의 밝기로 사건을 알아내 그 칸만 1인 특징을 낸다 (fake_encoder와 같은 공간)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        import univfd
        from PIL import Image
        self.calls += 1
        refs = [univfd.preprocess(Image.new("RGB", (8, 8), (g, g, g)))[0].mean() for g in GRAYS]
        return np.stack([onehot(int(np.argmin([abs(v[0].mean() - r) for r in refs]))) for v in x])


def test_main_with_original_photos_reads_photo_files(tmp_path):
    data = make_data(tmp_path)
    write_original_photos(data)
    out, model = tmp_path / "out", FakeImageModel()
    args = ["--data", str(data), "--commfor", str(tmp_path / "commfor.csv"), "--factcheck", str(tmp_path / "fc.csv"),
            "--factcheck-nosearch", str(tmp_path / "fc_nosearch.csv"), "--out", str(out)]  # 기본값 = 원본 사진
    assert ue.main(args, text_encoder=fake_encoder, image_model=model) == 0 and model.calls > 0
    with open(out / "unified_predictions.csv", newline="", encoding="utf-8") as f:
        rows = {r["item_id"]: r for r in csv.DictReader(f)}
    assert rows["i-TTx"]["context"] == "MISMATCH" and rows["i-TT"]["context"] == "MATCH"
    assert [rows["i-TTx"][e] for e in ("exp1", "exp2")] == ["TRUE", "FALSE"]
    ctx = json.loads((out / "unified_context.json").read_text(encoding="utf-8"))
    assert ctx["photos"] == "original" and ctx["val_accuracy"] == 1.0
    assert (data / "unified_eval" / "features").exists()  # 원본 사진 특징은 따로 저장 (정규화 특징은 건드리지 않음)
    calls = model.calls
    assert ue.main(args, text_encoder=fake_encoder, image_model=model) == 0 and model.calls == calls  # 두 번째는 저장분 재사용
