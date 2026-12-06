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


# ---------------------------------------------------------------------------
# 통일 평가 세트 (Exp 1–6)
# ---------------------------------------------------------------------------
def unified_rows():
    """종류마다 2문항. Exp 1은 맥락 불일치(TT_x)를 놓치고, Exp 2–5는 잡는다. Exp 4는 정상 1개를 오탐, Exp 5는 안 함."""
    rows = []
    for kind in br.UNIFIED_TYPES:
        for k in range(2):
            label = "TRUE" if kind == "TT" else "FALSE"
            exp1 = "TRUE" if kind in ("TT", "TT_x") else "FALSE"
            exp2 = "TRUE" if kind == "TT" else "FALSE"
            exp4 = "FALSE" if (kind == "TT" and k == 0) else exp2
            rows.append({"item_id": f"{kind}-{k}", "type": kind, "label": label,
                         "exp1": exp1, "exp2": exp2, "exp3": exp2, "exp4": exp4, "exp5": exp2, "exp6": exp2})
    return rows


def test_unified_summary_counts_false_as_positive():
    s = br.unified_summary(unified_rows())
    assert list(s["metrics"]) == ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "always_false"]
    e1, e2, e4, af = (s["metrics"][k] for k in ("exp1", "exp2", "exp4", "always_false"))
    assert e1["Accuracy"] == pytest.approx(0.8) and e1["Recall"] == pytest.approx(6 / 8)  # TT_x 2개를 놓침
    assert e2["Accuracy"] == 1.0 and e2["F1"] == 1.0
    assert e4["FPR"] == pytest.approx(0.5) and e4["Precision"] == pytest.approx(8 / 9)
    assert af["Accuracy"] == pytest.approx(0.8) and af["Balanced Accuracy"] == pytest.approx(0.5)
    assert s["types"]["exp1"] == {"TT": 1.0, "TT_x": 0.0, "TF": 1.0, "FT": 1.0, "FF": 1.0}
    assert s["types"]["exp4"]["TT"] == pytest.approx(0.5)


def test_unified_table_uses_pdf_metrics_and_adds_baseline_gap_only_when_given():
    s = br.unified_summary(unified_rows())
    table = br.unified_table(s)
    header = table.splitlines()[0]
    assert header == ("| 실험 | 구성 | Accuracy | False Precision | False Recall | False F1 | Balanced Acc. | "
                      "1번 실수 (FPR) |")
    assert [r.split("|")[1].strip() for r in table.splitlines()[2:]] == [
        "Exp 1", "Exp 2", "Exp 3", "Exp 4", "**Exp 5**", "Exp 6", "Always FALSE"]  # 굵게 = 최종 모델
    assert "(최종)" in table.splitlines()[6] and "(메인)" not in table
    baseline = {r["item_id"]: ("TRUE" if r["type"] in ("TT", "TT_x", "TF") else "FALSE") for r in unified_rows()}
    s = br.unified_summary(unified_rows(), baseline)
    table = br.unified_table(s)
    assert table.splitlines()[0].endswith("| Baseline 대비 (False F1) |")
    lines = table.splitlines()[2:]
    assert lines[-2].split("|")[1].strip() == "Qwen Baseline" and lines[-2].rstrip(" |").endswith("기준")
    gap = (s["metrics"]["exp2"]["F1"] - s["metrics"]["baseline"]["F1"]) * 100
    assert lines[1].rstrip(" |").endswith(f"{gap:+.2f}%p")


def test_unified_type_table_has_one_column_per_type():
    table = br.unified_type_table(br.unified_summary(unified_rows()))
    assert table.splitlines()[0] == ("| 실험 | TT 정상 | TT_x 맥락 불일치 | TF 거짓 글 | FT AI 사진 | FF 둘 다 가짜 |")
    assert table.splitlines()[2] == "| Exp 1 | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% |"


def test_read_baseline_needs_the_same_items(tmp_path):
    rows = unified_rows()
    path = tmp_path / "baseline.csv"
    write_csv(path, [{"item_id": r["item_id"], "prediction": "false"} for r in rows])
    got = br.read_baseline(path, "prediction", {r["item_id"] for r in rows})
    assert set(got.values()) == {"FALSE"} and len(got) == len(rows)
    write_csv(path, [{"item_id": r["item_id"], "prediction": "FALSE"} for r in rows[:-1]])
    with pytest.raises(SystemExit, match="문항"):
        br.read_baseline(path, "prediction", {r["item_id"] for r in rows})
    write_csv(path, [{"item_id": r["item_id"], "prediction": "MAYBE"} for r in rows])
    with pytest.raises(SystemExit, match="TRUE/FALSE"):
        br.read_baseline(path, "prediction", {r["item_id"] for r in rows})


def test_context_split_stats_counts_true_pairs_below_threshold():
    rows = [{"type": "TT", "split": "test1_nyt_mj", "cosine": "0.30"}, {"type": "TT", "split": "test1_nyt_mj", "cosine": "0.10"},
            {"type": "TT", "split": "test2_bbc_dalle", "cosine": "0.10"}, {"type": "TT_x", "split": "test2_bbc_dalle", "cosine": "0.10"}]
    assert br.context_split_stats(rows, 0.2) == {"test1_nyt_mj": 0.5, "test2_bbc_dalle": 1.0}  # TT만 센다


def fake_unified():
    """claims_unified가 보는 값만 채운 결과 (실제 결과와 같은 방향)."""
    m = lambda acc, f1, ba, fpr: {"Accuracy": acc, "F1": f1, "Balanced Accuracy": ba, "FPR": fpr}  # noqa: E731
    metrics = {"exp1": m(0.72, 0.82, 0.64, 0.49), "exp2": m(0.82, 0.895, 0.64, 0.67), "exp3": m(0.80, 0.88, 0.62, 0.68),
               "exp4": m(0.83, 0.89, 0.72, 0.46), "exp5": m(0.84, 0.895, 0.76, 0.42),
               "exp6": m(0.81, 0.88, 0.69, 0.50),  # Exp 5를 조금 바꿔도(다른 시험) Exp 6 문장은 그대로 맞게 떨어뜨려 둠
               "always_false": m(0.80, 0.889, 0.5, 1.0)}
    metrics["exp5"]["Recall"], metrics["exp6"]["Recall"] = 0.938, 0.944
    types = {"exp1": {"TT": 0.51, "TT_x": 0.48, "TF": 0.88}, "exp2": {"TT": 0.33, "TT_x": 0.94, "TF": 0.92},
             "exp3": {"TT": 0.32, "TT_x": 0.93, "TF": 0.84}, "exp4": {"TT": 0.54, "TT_x": 0.90, "TF": 0.86},
             "exp5": {"TT": 0.58, "TT_x": 0.90, "TF": 0.86}}
    split = {"test1_nyt_mj": 0.13, "test2_bbc_dalle": 0.37, "test3_cnn_dalle": 0.42, "test4_bbc_sdxl": 0.36, "test5_cnn_sdxl": 0.43}
    return {"metrics": metrics, "types": types}, split


def test_unified_claims_hold_for_consistent_results():
    assert [c for c, ok in br.claims_unified(*fake_unified()) if not ok] == []


@pytest.mark.parametrize("break_it, flagged", [
    (lambda s, sp: s["metrics"]["exp2"].update(F1=0.88), "Always FALSE"),
    (lambda s, sp: s["types"]["exp2"].update(TT=0.60), "TT"),
    (lambda s, sp: sp.update(test1_nyt_mj=0.50), "NYT"),
    (lambda s, sp: s["types"]["exp3"].update(TF=0.95), "웹 검색"),
    (lambda s, sp: s["metrics"]["exp2"].update(**{"Balanced Accuracy": 0.75}), "Exp 4"),
    (lambda s, sp: s["metrics"]["exp5"].update(FPR=0.47), "Exp 4→5"),
    (lambda s, sp: s["metrics"]["exp6"].update(FPR=0.41), "Exp 5→6"),
])
def test_each_unified_claim_catches_its_own_mistake(break_it, flagged):
    s, split = fake_unified()
    break_it(s, split)
    broken = [c for c, ok in br.claims_unified(s, split) if not ok]
    assert len(broken) == 1 and flagged in broken[0]


def test_unified_values_fill_numbers_tables_and_context():
    s = br.unified_summary(unified_rows())
    ctx = {"threshold": 0.2184, "val_accuracy": 0.85, "val_items": 2344}
    split = {"test1_nyt_mj": 0.13, "test2_bbc_dalle": 0.37, "test5_cnn_sdxl": 0.43}
    v = br.unified_values(s, ctx, split)
    assert (v["ctx_threshold"], v["ctx_val_accuracy"], v["ctx_val_items"]) == ("0.218", "85.00%", "2,344")
    assert (v["ctx_tt_below_nyt"], v["ctx_tt_below_low"], v["ctx_tt_below_high"]) == ("13.00%", "37.00%", "43.00%")
    assert v["u_exp2_accuracy"] == "100.00%" and v["u_af_f1"] == "88.89%" and v["u_af_ba"] == "50.00%"
    assert v["u_exp1_tt_x"] == "0.00%" and v["u_exp4_tt"] == "50.00%"
    assert v["table_unified"].startswith("| 실험 | 구성 |") and "TT_x 맥락 불일치" in v["table_unified_types"]


def test_baseline_note_changes_once_baseline_is_given():
    ctx = {"threshold": 0.2, "val_accuracy": 0.85, "val_items": 4}
    split = {"test1_nyt_mj": 0.1, "test2_bbc_dalle": 0.4}
    rows = unified_rows()
    waiting = br.unified_values(br.unified_summary(rows), ctx, split)["baseline_note"]
    assert "--baseline" in waiting
    given = br.unified_values(br.unified_summary(rows, {r["item_id"]: "FALSE" for r in rows}), ctx, split)["baseline_note"]
    assert "--baseline" not in given and "False F1" in given


def test_exp4_claim_compares_fpr_with_exp2_only():
    # Exp 1은 맥락 모듈이 없어 정상 오탐이 적을 수 있다. Exp 4 문장은 사진만 바꾼 Exp 2와의 FPR 비교만 말한다.
    s, split = fake_unified()
    s["metrics"]["exp1"]["FPR"] = 0.30
    assert [c for c, ok in br.claims_unified(s, split) if not ok] == []
    s["metrics"]["exp4"]["FPR"] = 0.70  # Exp 2(0.67)보다 높아지면 틀림
    broken = [c for c, ok in br.claims_unified(s, split) if not ok]
    assert len(broken) == 1 and "Exp 4" in broken[0]


def test_exp4_claim_needs_the_highest_accuracy():
    s, split = fake_unified()
    s["metrics"]["exp2"]["Accuracy"] = 0.84  # Exp 4(0.83)보다 높음
    broken = [c for c, ok in br.claims_unified(s, split) if not ok]
    assert len(broken) == 1 and "Exp 4" in broken[0]


def test_exp5_claim_needs_better_f1_and_balanced_accuracy_than_exp4_and_the_best_of_all():
    for change in ({"F1": 0.885}, {"Balanced Accuracy": 0.70}, {"Accuracy": 0.82}):
        s, split = fake_unified()
        s["metrics"]["exp5"].update(change)
        broken = [c for c, ok in br.claims_unified(s, split) if not ok]
        assert len(broken) == 1 and "Exp 4→5" in broken[0]


def test_exp6_claim_needs_higher_recall_but_worse_fpr_accuracy_f1_and_balanced_accuracy_than_exp5():
    # Exp 6 문장: 놓친 가짜는 줄었지만(Recall↑) 정상 오탐이 늘고(FPR↑) Accuracy·False F1·Balanced Accuracy는 내려갔다
    for change in ({"Recall": 0.930}, {"FPR": 0.41}, {"Accuracy": 0.85}, {"F1": 0.90}, {"Balanced Accuracy": 0.77}):
        s, split = fake_unified()
        s["metrics"]["exp6"].update(change)
        broken = [c for c, ok in br.claims_unified(s, split) if not ok]
        assert len(broken) == 1 and "Exp 5→6" in broken[0], change


def test_mcnemar_counts_disagreements_and_gives_an_exact_p_value():
    rows = ([{"label": "TRUE", "a": "TRUE", "b": "FALSE"}] * 2 + [{"label": "TRUE", "a": "FALSE", "b": "TRUE"}] * 8
            + [{"label": "FALSE", "a": "FALSE", "b": "FALSE"}] * 5)
    only_a, only_b, p = br.mcnemar(rows, "a", "b")
    assert (only_a, only_b) == (2, 8) and p == pytest.approx(0.109375)  # 2 * P(X<=2), X~B(10, 0.5)


def test_exp4_claim_is_about_exp1_to_4_only():
    s, split = fake_unified()
    s["metrics"]["exp5"] = {"Accuracy": 0.90, "F1": 0.93, "Balanced Accuracy": 0.80, "FPR": 0.30,  # Exp 5가 더 좋아도
                            "Recall": 0.938}
    s["types"]["exp5"] = {"TT": 0.70, "TT_x": 0.90, "TF": 0.86}
    assert not [c for c, ok in br.claims_unified(s, split) if not ok and "Exp 4" in c]


def test_texture_values_show_exp5_threshold_and_how_often_the_crop_moved():
    v = br.texture_values({"threshold": 0.00041234, "val_accuracy": 0.8012, "val_images": 2344,
                           "test_accuracy": 0.8321, "test_moved_share": 0.6789})
    assert v == {"cft_threshold": "0.000412", "cft_val_accuracy": "80.12%", "cft_val_images": "2,344",
                 "cft_test_accuracy": "83.21%", "cft_test_moved": "67.89%"}


def test_multicrop_values_show_exp6_threshold_and_how_often_all_five_crops_were_used():
    v = br.multicrop_values({"threshold": 0.00012345, "val_accuracy": 0.8123, "val_images": 2344,
                             "test_accuracy": 0.8456, "test_full_crops_share": 1.0, "val_full_crops_share": 0.9889})
    assert v == {"cfm_threshold": "0.000123", "cfm_val_accuracy": "81.23%", "cfm_val_images": "2,344",
                 "cfm_test_accuracy": "84.56%", "cfm_test_full": "100.00%", "cfm_val_full": "98.89%"}


def test_commfor_values_show_threshold_and_validation_accuracy():
    v = br.commfor_values({"threshold": 0.000294998754, "val_accuracy": 0.765358361774744, "val_images": 2344,
                           "test_accuracy": 0.7836})
    assert v == {"cf_threshold": "0.000295", "cf_val_accuracy": "76.54%", "cf_val_images": "2,344",
                 "cf_test_accuracy": "78.36%"}


# ---------------------------------------------------------------------------
# 조각 수별 분석 (Exp 6 결과를 본 뒤: 1~5개, 기준값은 k마다 validation에서)
# ---------------------------------------------------------------------------
def crop_rows():
    """사진 p0(진짜)·p1(AI)를 쓰는 통일 세트 문항 4개."""
    def item(item_id, image_id, label, kind, text, ctx):
        return {"item_id": item_id, "image_id": image_id, "label": label, "type": kind,
                "text_search": text, "context": ctx}
    return [item("a", "p0", "TRUE", "TT", "TRUE", "MATCH"), item("b", "p1", "FALSE", "FT", "TRUE", "MATCH"),
            item("c", "p0", "FALSE", "TT_x", "TRUE", "MISMATCH"), item("d", "p0", "FALSE", "TF", "FALSE", "MATCH")]


def crop_by_count():
    return {1: {"threshold": 0.3, "preds": {"p0": 0, "p1": 1}, "labels": {"p0": 0, "p1": 1}},
            5: {"threshold": 0.2, "preds": {"p0": 1, "p1": 1}, "labels": {"p0": 0, "p1": 1}}}


def test_crop_count_summary_runs_the_same_flow_as_the_pipeline():
    s = br.crop_count_summary(crop_by_count(), crop_rows())
    assert s[1]["Accuracy"] == 1.0 and s[1]["real_as_ai"] == 0.0 and s[1]["ai_as_ai"] == 1.0
    assert s[5]["FPR"] == 1.0 and s[5]["Accuracy"] == 0.75  # 진짜 사진 p0를 AI로 보면 정상(TT) 문항이 틀림
    assert s[5]["threshold"] == 0.2


def test_crop_count_table_names_exp5_and_exp6_rows():
    lines = br.crop_count_table(br.crop_count_summary(crop_by_count(), crop_rows())).splitlines()
    assert lines[0].startswith("| 조각 수 | 기준값 |") and "1번 실수" in lines[0] and "2번 실수" in lines[0]
    assert lines[2].startswith("| **1 (Exp 5)** |") and lines[3].startswith("| 5 (Exp 6) |")


def test_crop_count_claims_check_the_ends_match_exp5_and_exp6_and_f1_keeps_falling():
    def m(acc, f1, fpr, fnr):
        return {"Accuracy": acc, "F1": f1, "FPR": fpr, "FNR": fnr}
    summary = {1: m(0.85, 0.91, 0.50, 0.06), 2: m(0.849, 0.909, 0.503, 0.062), 5: m(0.84, 0.905, 0.56, 0.056)}
    usum = {"metrics": {"exp5": m(0.85, 0.91, 0.50, 0.06), "exp6": m(0.84, 0.905, 0.56, 0.056)}}
    assert [c for c, ok in br.claims_crop_count(summary, usum) if not ok] == []
    summary[2]["F1"] = 0.92
    assert [c for c, ok in br.claims_crop_count(summary, usum) if not ok] == ["조각을 늘릴수록(1→5) False F1이 계속 내려간다"]
    summary[2]["F1"] = 0.909
    usum["metrics"]["exp6"]["F1"] = 0.906
    broken = [c for c, ok in br.claims_crop_count(summary, usum) if not ok]
    assert len(broken) == 1 and "Exp 5·Exp 6" in broken[0]


def test_baseline_claim_only_when_baseline_is_given():
    s, split = fake_unified()
    assert not [c for c, ok in br.claims_unified(s, split) if "Baseline" in c]
    s["metrics"]["baseline"] = {"Accuracy": 0.796, "F1": 0.8835, "Balanced Accuracy": 0.539, "FPR": 0.889, "FNR": 0.033}
    s["metrics"]["exp5"]["FNR"] = 0.061
    assert [c for c, ok in br.claims_unified(s, split) if not ok] == []
    for change in ({"F1": 0.893},   # Exp 5(0.895)보다는 낮아도 Always FALSE(0.889)보다 높으면 "F1이 Always FALSE보다 낮다"가 틀림
                   {"FNR": 0.07},   # 2번 실수가 Exp 5보다 많으면 "2번 실수는 적다"가 틀림
                   {"FPR": 0.40}):  # 1번 실수가 Exp 5(0.42)보다 적으면 틀림
        base = dict(s["metrics"]["baseline"])
        s["metrics"]["baseline"].update(change)
        broken = [c for c, ok in br.claims_unified(s, split) if not ok]
        assert len(broken) == 1 and "Baseline" in broken[0], change
        s["metrics"]["baseline"] = base


def test_unified_values_include_the_miss_rate_for_the_2nd_error():
    v = br.unified_values(br.unified_summary(unified_rows()), {"threshold": 0.2, "val_accuracy": 0.8, "val_items": 4},
                          {"test1_nyt_mj": 0.1, "test2_bbc_dalle": 0.4})
    assert v["u_exp1_fnr"] == "25.00%" and v["u_exp2_fnr"] == "0.00%"  # Exp 1은 FALSE 8개 중 TT_x 2개를 놓침
