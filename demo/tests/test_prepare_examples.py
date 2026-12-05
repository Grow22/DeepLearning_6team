"""시연 예시 묶음 만들기: 평가 결과 파일로 단계별 결과를 다시 세우고, 최종 판정이 평가와 같은지 확인한다."""
from __future__ import annotations

import csv
import json

import pytest
from PIL import Image

import prepare_examples
from engine import pipeline
from conftest import DEMO

PROFILE = pipeline.load_profile(DEMO / "profiles" / "exp4.json")
THR = PROFILE["photo"]["threshold"]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def files(tmp_path):
    photos = tmp_path / "ai_photos"
    for sub in ("images/test1_nyt_mj", "normalized/test1_nyt_mj"):
        (photos / sub).mkdir(parents=True)
    for n, color in ((1, "red"), (2, "blue")):
        Image.new("RGB", (400, 300), color).save(photos / f"images/test1_nyt_mj/{n}.jpg")
        Image.new("RGB", (256, 256), color).save(photos / f"normalized/test1_nyt_mj/{n}.jpg")
    items = [
        {"item_id": "cross-a", "split": "test1_nyt_mj", "image_path": "images/test1_nyt_mj/1.jpg",
         "normalized_path": "normalized/test1_nyt_mj/1.jpg", "text": "True caption.", "type": "TT", "label": "TRUE"},
        {"item_id": "cross-b", "split": "test1_nyt_mj", "image_path": "images/test1_nyt_mj/2.jpg",
         "normalized_path": "normalized/test1_nyt_mj/2.jpg", "text": "True caption.", "type": "FT", "label": "FALSE"},
        {"item_id": "ctx-c", "split": "test1_nyt_mj", "image_path": "images/test1_nyt_mj/1.jpg",
         "normalized_path": "normalized/test1_nyt_mj/1.jpg", "text": "Other caption.", "type": "TT_x", "label": "FALSE"},
    ]
    write_csv(photos / "unified_test.csv", items)
    preds = [
        {"item_id": "cross-a", "image_id": "img-1", "text_id": "t1", "image_commfor": "REAL", "p_false_search": 0.1,
         "text_search": "TRUE", "cosine": "0.300000", "context": "MATCH", "exp4": "TRUE"},
        {"item_id": "cross-b", "image_id": "img-2", "text_id": "t1", "image_commfor": "FAKE", "p_false_search": 0.1,
         "text_search": "TRUE", "cosine": "0.250000", "context": "MATCH", "exp4": "FALSE"},
        {"item_id": "ctx-c", "image_id": "img-1", "text_id": "t2", "image_commfor": "REAL", "p_false_search": 0.08,
         "text_search": "TRUE", "cosine": "0.100000", "context": "MISMATCH", "exp4": "FALSE"},
    ]
    write_csv(tmp_path / "preds.csv", preds)
    write_csv(tmp_path / "commfor.csv", [{"image_id": "img-1", "score": THR / 10}, {"image_id": "img-2", "score": 0.9}])
    facts = [
        {"id": "t1", "verdict": "TRUE", "p_false": 0.1, "reason": "Confirmed.", "queries": ["q"], "searches": 1,
         "citations": [{"url": "https://a.com/1", "title": "A"}, {"url": "https://a.com/1", "title": "A"}],
         "urls": ["https://b.com/2"]},
        {"id": "t2", "verdict": "TRUE", "p_false": 0.08, "reason": "Also confirmed.", "queries": [], "searches": 2,
         "citations": [], "urls": ["https://c.com/3"]},
    ]
    (tmp_path / "facts.jsonl").write_text("\n".join(json.dumps(f) for f in facts), encoding="utf-8")
    write_csv(tmp_path / "baseline.csv", [{"item_id": i["item_id"], "prediction": "FALSE", "raw_output": "FALSE"}
                                          for i in items])
    return {"photos": photos, "predictions": tmp_path / "preds.csv", "commfor": tmp_path / "commfor.csv",
            "factcheck": tmp_path / "facts.jsonl", "baseline": tmp_path / "baseline.csv", "out": tmp_path / "out"}


def build(files, ids):
    return prepare_examples.build_from_evaluation(
        [{"id": i, "kind": k} for i, k in ids], PROFILE, files["photos"], files["predictions"], files["commfor"],
        files["factcheck"], files["baseline"], files["out"])


def test_rebuilds_stage_results_and_final_verdict(files):
    examples = build(files, [("cross-a", "TT"), ("cross-b", "FT"), ("ctx-c", "TT_x")])
    by_id = {e["id"]: e for e in examples}

    a = {s["key"]: s for s in by_id["cross-a"]["result"] if s["event"] == "stage"}
    assert [a[k]["status"] for k in ("photo", "text", "context")] == ["pass", "pass", "pass"]
    assert by_id["cross-a"]["result"][-1]["verdict"] == "TRUE"

    b = by_id["cross-b"]["result"]
    assert b[-1]["verdict"] == "FALSE" and b[-1]["caught_by"] == [1]
    assert b[2]["status"] == "skip"  # 1단계에서 걸리면 3단계는 보지 않는다

    c = by_id["ctx-c"]["result"]
    assert c[-1]["caught_by"] == [3] and c[2]["score"] == pytest.approx(0.1)


def test_text_stage_keeps_reason_and_deduplicated_sources(files):
    examples = build(files, [("cross-a", "TT")])
    text = next(s for s in examples[0]["result"] if s["event"] == "stage" and s["key"] == "text")
    assert text["detail"]["reason"] == "Confirmed."
    assert [s["url"] for s in text["detail"]["sources"]] == ["https://a.com/1", "https://b.com/2"]


def test_copies_photo_and_records_truth_and_baseline(files):
    examples = build(files, [("cross-a", "TT")])
    e = examples[0]
    assert (files["out"] / e["image"]).exists()
    assert e["truth"] == "TRUE" and e["baseline"]["prediction"] == "FALSE" and e["caption"] == "True caption."
    photo = next(s for s in e["result"] if s["event"] == "stage" and s["key"] == "photo")
    assert photo["detail"]["crop"].startswith("data:image/jpeg;base64,")


def test_refuses_when_files_disagree_with_the_evaluation(files):
    """점수와 판정이 안 맞으면(다른 파일을 섞은 경우) 묶음을 만들지 않는다."""
    rows = list(csv.DictReader(open(files["commfor"], encoding="utf-8")))
    rows[1]["score"] = THR / 100  # img-2는 평가에서 FAKE였는데 점수가 기준값보다 낮게
    write_csv(files["commfor"], rows)
    with pytest.raises(ValueError, match="평가"):
        build(files, [("cross-b", "FT")])


def test_live_updates_are_folded_into_their_stage():
    """실시간으로 만든 예시에서 뒤늦게 온 번역(update)은 해당 단계 결과에 합쳐 저장한다."""
    events = [{"event": "stage", "key": "photo", "detail": {}},
              {"event": "stage", "key": "text", "detail": {"reason": "Confirmed."}},
              {"event": "stage", "key": "context", "status": "pass"},
              {"event": "final", "verdict": "TRUE"},
              {"event": "update", "key": "text", "detail": {"reason_ko": "확인됐어요."}}]
    merged = prepare_examples.merge_updates(events)
    assert [e["event"] for e in merged] == ["stage", "stage", "stage", "final"]
    assert merged[1]["detail"] == {"reason": "Confirmed.", "reason_ko": "확인됐어요."}


def texture_profile():
    """Exp 5처럼: 무늬 조각(crop=texture), 평가 파일에서 볼 칸은 image_commfor_texture와 exp5."""
    return {**PROFILE, "id": "exp5", "photo": {**PROFILE["photo"], "crop": "texture"},
            "evaluation": {"photo_column": "image_commfor_texture", "final_column": "exp5"}}


def test_exp5_profile_reads_its_own_columns_and_checks_the_crop_box(files, tmp_path):
    preds = list(csv.DictReader(open(files["predictions"], encoding="utf-8")))
    for r in preds:
        r["image_commfor_texture"], r["exp5"] = r["image_commfor"], r["exp4"]
    preds[0]["image_commfor"], preds[0]["exp4"] = "FAKE", "FALSE"  # Exp 4 칸은 다르게: Exp 5 칸만 봐야 통과한다
    write_csv(files["predictions"], preds)
    left, top = (400 - 256) // 2, (300 - 256) // 2  # 단색 사진은 가운데가 뽑힌다
    texture = tmp_path / "texture.csv"
    write_csv(texture, [{"image_id": "img-1", "score": THR / 10, "left": left, "top": top},
                        {"image_id": "img-2", "score": 0.9, "left": left, "top": top}])
    examples = prepare_examples.build_from_evaluation(
        [{"id": "cross-a", "kind": "TT"}, {"id": "cross-b", "kind": "FT"}], texture_profile(), files["photos"],
        files["predictions"], texture, files["factcheck"], files["baseline"], files["out"])
    photo = next(s for s in examples[0]["result"] if s["event"] == "stage" and s["key"] == "photo")
    assert photo["detail"]["box"] == {"left": left, "top": top, "size": 256, "mode": "texture"}
    assert examples[0]["result"][-1]["verdict"] == "TRUE" and examples[1]["result"][-1]["verdict"] == "FALSE"
    write_csv(texture, [{"image_id": "img-1", "score": THR / 10, "left": left + 16, "top": top},
                        {"image_id": "img-2", "score": 0.9, "left": left, "top": top}])
    with pytest.raises(ValueError, match="조각"):  # 평가 때 고른 자리와 다르면 멈춘다
        prepare_examples.build_from_evaluation(
            [{"id": "cross-a", "kind": "TT"}], texture_profile(), files["photos"], files["predictions"], texture,
            files["factcheck"], files["baseline"], files["out"])


def test_korean_can_be_reused_from_another_pack_by_the_same_english_text(files, tmp_path):
    """다른 프로필 묶음에 같은 글·같은 판단 이유의 한국어가 있으면 다시 번역하지 않고 가져온다."""
    examples = build(files, [("cross-a", "TT"), ("cross-b", "FT")])
    other = {"examples": [{"caption": "True caption.", "caption_ko": "참인 글.",
                           "result": [{"event": "stage", "key": "text",
                                       "detail": {"reason": "Confirmed.", "reason_ko": "확인됐어요."}}]}]}
    path = tmp_path / "other.json"
    path.write_text(json.dumps(other, ensure_ascii=False), encoding="utf-8")
    known = prepare_examples.load_korean(path)
    missing = [prepare_examples.reuse_korean(e, known) for e in examples]
    a = examples[0]
    assert a["caption_ko"] == "참인 글." and missing[0] == 0
    text = next(s for s in a["result"] if s.get("key") == "text")
    assert text["detail"]["reason_ko"] == "확인됐어요."
    assert examples[1]["caption_ko"] == "참인 글."  # 같은 글이면 문항이 달라도 같은 번역
