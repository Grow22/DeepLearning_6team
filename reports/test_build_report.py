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


def fake_summary():
    """claims_of와 표가 보는 값만 채운 결과 묶음 (ours, splits, shares, qwen)."""
    m = lambda **kw: {"Accuracy": 0.7, "Balanced Accuracy": 0.7, "Macro F1": 0.7, "FPR": 0.5, "Recall": 0.9, **kw}  # noqa: E731
    ours = {"final": m(Accuracy=0.78), "always_false": m(Accuracy=0.75, **{"Balanced Accuracy": 0.5, "Macro F1": 0.43}),
            "text": m(Accuracy=0.84), "image": m(Accuracy=0.67)}
    splits = {s: {"image": m(Accuracy=0.97 if s.startswith("test1") else 0.5)} for s in br.TEST_SPLITS}
    shares = {"final_fp_image": 0.9}
    qwen = {"final": {k: m(Accuracy=0.74, **{"Balanced Accuracy": 0.59, "Macro F1": 0.59, "FPR": 0.58}) for k in br.QWEN_MODELS},
            "text": {"Qwen": m(Accuracy=0.65), "Text RAG": m(Accuracy=0.57), "Selective": m(Accuracy=0.65)},
            "image": {"Qwen": m(Accuracy=0.54), "Hybrid": m(Accuracy=0.64)}}
    return ours, splits, shares, qwen


def test_claims_hold_for_consistent_results():
    assert [c for c, ok in br.claims_of(*fake_summary()) if not ok] == []


@pytest.mark.parametrize("break_it, flagged", [
    (lambda o, s, sh, q: o["final"].update(Accuracy=0.745), "Always FALSE"),        # Qwen(0.74)보다는 높고 기준선(0.75)보다 낮음
    (lambda o, s, sh, q: s["test4_bbc_sdxl"]["image"].update(Accuracy=0.99), "test1"),
    (lambda o, s, sh, q: s["test3_cnn_dalle"]["image"].update(Accuracy=0.65), "DALL-E 3"),
    (lambda o, s, sh, q: sh.update(final_fp_image=0.4), "이미지 오탐"),
    (lambda o, s, sh, q: q["final"]["C"].update(FPR=0.40), "Qwen A–E"),
    (lambda o, s, sh, q: q["text"]["Selective"].update(Accuracy=0.90), "텍스트 Accuracy"),
    (lambda o, s, sh, q: o["image"].update(Accuracy=0.90), "텍스트 Accuracy"),     # 이미지 차이가 텍스트 차이보다 커짐
])
def test_each_claim_catches_its_own_mistake(break_it, flagged):
    parts = fake_summary()
    break_it(*parts)
    broken = [c for c, ok in br.claims_of(*parts) if not ok]
    assert len(broken) == 1 and flagged in broken[0]


def row_names(table: str) -> list[str]:
    return [line.split("|")[1].strip() for line in table.splitlines()[2:]]


def test_final_table_lists_ours_then_qwen_models_then_baseline():
    ours, _, _, qwen = fake_summary()
    table = br.final_table(ours, qwen)
    assert table.splitlines()[0] == "| 모델 | Accuracy | Balanced Acc. | Macro F1 | Recall (허위 탐지율) | FPR (정상 오탐률) |"
    assert row_names(table) == ["**우리: UnivFD + Claude**", "Qwen A", "Qwen B", "Qwen C", "Qwen D", "Qwen E", "Always FALSE"]
    assert table.splitlines()[2].split("|")[2].strip() == "78.00%"
    assert row_names(br.final_table(ours, None)) == ["**우리: UnivFD + Claude**", "Always FALSE"]


def test_detector_table_puts_our_row_first_in_each_group():
    ours, _, _, qwen = fake_summary()
    table = br.detector_table(ours, qwen)
    assert table.splitlines()[0] == "| 판별기 | Accuracy | Recall (허위 탐지율) | FPR (정상 오탐률) |"
    assert row_names(table) == ["**텍스트: Claude Haiku + 웹 검색 (우리)**", "텍스트: Qwen (팀원)", "텍스트: Text RAG (팀원)",
                                "텍스트: Selective Text RAG (팀원)", "**이미지: UnivFD (우리)**", "이미지: Qwen (팀원)",
                                "이미지: Image RAG + GenD (팀원)"]
    assert row_names(br.detector_table(ours, None)) == ["**텍스트: Claude Haiku + 웹 검색 (우리)**", "**이미지: UnivFD (우리)**"]


def test_plot_all_draws_only_the_split_figure(tmp_path):
    d, fact, image = make_inputs(tmp_path)
    items = br.load_items(d, fact, image, image_threshold=0.5)
    assert br.plot_all(tmp_path / "figures", items) == ["split_accuracy.png"]
    assert [p.name for p in (tmp_path / "figures").iterdir()] == ["split_accuracy.png"]


def test_render_fills_every_placeholder_and_refuses_unknown_ones():
    assert br.render("정확도 <<acc>>, 표\n<<table>>", {"acc": "80.0%", "table": "| a |"}) == "정확도 80.0%, 표\n| a |"
    with pytest.raises(KeyError):
        br.render("<<missing>>", {})
