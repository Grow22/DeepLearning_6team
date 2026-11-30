"""build_report.py 시험. 실행: python -m pytest -q reports"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report as br  # noqa: E402


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_binary_metrics_matches_hand_count():
    # 실제 허위 3개 중 2개 탐지(TP 2, FN 1), 실제 정상 2개 중 1개 오탐(FP 1, TN 1)
    m = br.binary_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert (m["TP"], m["TN"], m["FP"], m["FN"]) == (2, 1, 1, 1)
    assert m["Accuracy"] == pytest.approx(0.6)
    assert m["Precision"] == pytest.approx(2 / 3) and m["Recall"] == pytest.approx(2 / 3) and m["F1"] == pytest.approx(2 / 3)
    assert m["Macro F1"] == pytest.approx((2 / 3 + 0.5) / 2)  # 정상 클래스 F1 = 0.5
    assert m["Specificity"] == pytest.approx(0.5) and m["Balanced Accuracy"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert m["FPR"] == pytest.approx(0.5) and m["FNR"] == pytest.approx(1 / 3)


def test_binary_metrics_counts_zero_division_as_zero():
    m = br.binary_metrics([1, 0], [0, 0])  # 허위라고 한 게 하나도 없음
    assert m["Precision"] == 0 and m["F1"] == 0 and m["Recall"] == 0
    assert m["Macro F1"] == pytest.approx((0 + 2 / 3) / 2)  # 정상 F1: 정밀도 1/2, 재현율 1


def make_inputs(tmp_path):
    """사진 2장(AI 1, 진짜 1) × 글 2개(사실 1, 거짓 1) = 문항 4개."""
    d = tmp_path / "data"
    texts = {"t": "The mayor opened the new bridge on Monday.", "f": "The mayor closed the old bridge on Friday."}
    items = []
    for img, is_ai in (("images/test1_nyt_mj/0.jpg", 1), ("images/test1_nyt_mj/1.jpg", 0)):
        for key, fake in (("t", 0), ("f", 1)):
            items.append({"item_id": f"cross-test1_nyt_mj-{len(items):04d}", "split": "test1_nyt_mj", "image_path": img,
                          "text": texts[key], "is_ai": is_ai, "text_fake": fake, "normalized_path": ""})
    write_csv(d / "ai_photos" / "cross_test.csv", items)
    write_csv(d / "ai_photos" / "ai_photos.csv", [
        {"image_id": "test1_nyt_mj-00000", "split": "test1_nyt_mj", "label": 1, "image_path": "images/test1_nyt_mj/0.jpg"},
        {"image_id": "test1_nyt_mj-00001", "split": "test1_nyt_mj", "label": 0, "image_path": "images/test1_nyt_mj/1.jpg"}])
    fact = tmp_path / "factcheck_scores.csv"  # 사실 글은 맞게, 거짓 글은 놓침 (근거 부족, 0.3)
    write_csv(fact, [{"text_id": br.text_id(texts["t"]), "source": "NYT", "label_fake": 0, "verdict": "TRUE", "p_false": 0.1, "searches": 1},
                     {"text_id": br.text_id(texts["f"]), "source": "NYT", "label_fake": 1, "verdict": "INSUFFICIENT", "p_false": 0.3, "searches": 2}])
    image = tmp_path / "image_scores.csv"  # AI 사진 0.6, 진짜 사진 0.2 → 기준 0.5면 둘 다 맞힘
    write_csv(image, [{"image_id": "test1_nyt_mj-00000", "split": "test1_nyt_mj", "score": 0.6},
                      {"image_id": "test1_nyt_mj-00001", "split": "test1_nyt_mj", "score": 0.2}])
    return d, fact, image


def test_load_items_joins_predictions_and_applies_the_and_rule(tmp_path):
    d, fact, image = make_inputs(tmp_path)
    items = {r["item_id"]: r for r in br.load_items(d, fact, image, image_threshold=0.5)}
    assert len(items) == 4
    a = items["cross-test1_nyt_mj-0000"]  # AI 사진 + 사실 글 → 정답 FALSE, 사진을 FAKE로 맞혀서 FALSE
    assert (a["text_truth"], a["image_truth"], a["final_truth"]) == ("TRUE", "FAKE", "FALSE")
    assert (a["text_prediction"], a["image_prediction"], a["final_prediction"]) == ("TRUE", "FAKE", "FALSE")
    b = items["cross-test1_nyt_mj-0003"]  # 진짜 사진 + 거짓 글 → 글을 놓쳐서 최종 TRUE (오답)
    assert (b["final_truth"], b["text_verdict"], b["final_prediction"]) == ("FALSE", "INSUFFICIENT", "TRUE")
    c = items["cross-test1_nyt_mj-0002"]  # 진짜 사진 + 사실 글 → 정상
    assert (c["final_truth"], c["final_prediction"]) == ("TRUE", "TRUE")
    strict = {r["item_id"]: r for r in br.load_items(d, fact, image, image_threshold=0.7)}
    assert strict["cross-test1_nyt_mj-0000"]["image_prediction"] == "REAL"  # 기준값을 올리면 0.6은 REAL


def test_load_items_refuses_missing_predictions(tmp_path):
    d, fact, image = make_inputs(tmp_path)
    rows = list(csv.DictReader(open(fact, encoding="utf-8")))[:1]
    write_csv(fact, rows)
    with pytest.raises(SystemExit, match="글 판정"):
        br.load_items(d, fact, image, image_threshold=0.5)


def fake_summary(final_acc=0.78, text_fpr=0.09):
    """claims_of가 보는 값만 채운 결과 묶음."""
    m = lambda **kw: {"Accuracy": 0.7, "Balanced Accuracy": 0.7, "Macro F1": 0.7, "FPR": 0.5, "Recall": 0.9,  # noqa: E731
                      "Specificity": 0.45, **kw}
    ours = {"final": m(Accuracy=final_acc), "always_false": m(Accuracy=0.75, **{"Balanced Accuracy": 0.5, "Macro F1": 0.43}),
            "text": m(Accuracy=0.84, FPR=text_fpr, Recall=0.76, Specificity=0.91), "image": m(Accuracy=0.67, FPR=0.43),
            "image_original": m(Accuracy=0.70)}
    splits = {s: {"image": m(Accuracy=0.97 if s.startswith("test1") else 0.5), "text": m()} for s in br.TEST_SPLITS}
    for s in ("test4_bbc_sdxl", "test5_cnn_sdxl"):
        splits[s]["image"] = m(Accuracy=0.68, Recall=0.9, Specificity=0.45)
    orig = {s: {"image": m(Accuracy={"test2_bbc_dalle": 0.6, "test4_bbc_sdxl": 0.8}.get(s, 0.5))} for s in br.TEST_SPLITS}
    cases = {("TRUE", "REAL"): 0.5, ("TRUE", "FAKE"): 0.8, ("FALSE", "REAL"): 0.88, ("FALSE", "FAKE"): 0.95}
    shares = {"final_fp_image": 0.9, "text_missed_insufficient": 0.67, "auc_norm": 0.74, "auc_orig": 0.76}
    qwen = {"final": {k: m(Accuracy=0.74, **{"Balanced Accuracy": 0.59 if k == "A" else 0.55, "Macro F1": 0.59, "FPR": 0.58,
                                             "Recall": 0.96 if k == "D" else 0.85}) for k in br.QWEN_MODELS},
            "text": {"Qwen": m(Accuracy=0.65)}, "image": {"Hybrid": m(Accuracy=0.64)}}
    return ours, splits, orig, cases, shares, qwen


def test_claims_hold_for_consistent_results_and_flag_the_broken_one():
    assert [c for c, ok in br.claims_of(*fake_summary()) if not ok] == []
    broken = [c for c, ok in br.claims_of(*fake_summary(final_acc=0.70, text_fpr=0.6)) if not ok]
    assert any("Always FALSE" in c for c in broken) and any("텍스트 FPR" in c for c in broken)


def test_render_fills_every_placeholder_and_refuses_unknown_ones():
    assert br.render("정확도 <<acc>>, 표\n<<table>>", {"acc": "80.0%", "table": "| a |"}) == "정확도 80.0%, 표\n| a |"
    with pytest.raises(KeyError):
        br.render("<<missing>>", {})
