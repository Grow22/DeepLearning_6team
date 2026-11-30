"""합성 데이터로 make_unified_test.py를 시험한다. 실행: python -m pytest -q data_preparation"""
import csv
import json
from collections import Counter

import pytest

import make_cross_test as mc
import make_unified_test as mu

# 사건 i와 i+6은 같은 주제 단어(예: flood)를 나눠 가진 '비슷한 다른 사건'이다.
FAMILIES = [("flood", "river", "boats"), ("election", "ballot", "voters"), ("blaze", "smoke", "firefighters"),
            ("court", "judge", "trial"), ("stocks", "traders", "exchange"), ("stadium", "fans", "match")]
SECOND = [("dam", "rescue"), ("debate", "polls"), ("forest", "evacuation"),
          ("verdict", "jury"), ("market", "crash"), ("league", "final")]
N_EVENTS = 12
SPLITS = mc.TEST_SPLITS + [mu.VAL_SPLIT]


def split_rows(prefix):
    """앞 절반은 지어낸 글(AI), 뒤 절반은 기사 글(진짜). 같은 순번끼리 같은 사건."""
    events = list(FAMILIES) + [(a, d, e) for (a, _, _), (d, e) in zip(FAMILIES, SECOND)]
    fakes, reals = [], []
    for i, (a, b, c) in enumerate(events):
        key = f"{prefix}event{i}"
        reals.append((f"{a} {b} {key} officials", 0))
        fakes.append((f"shocking {a} {c} {key} scandal", 1))
    return fakes + reals


def family(text):
    return text.split()[0]


@pytest.fixture(scope="module")
def rows_by_split():
    return {split: split_rows(f"s{k}x") for k, split in enumerate(SPLITS)}


@pytest.fixture(scope="module")
def built(rows_by_split):
    return mu.build_unified(rows_by_split, seed=42)


def test_five_types_with_equal_counts_and_labels(built, rows_by_split):
    table, stats = built
    mu.verify_unified(table, rows_by_split)
    assert len(table) == 5 * N_EVENTS * len(SPLITS)
    for split in SPLITS:
        counts = Counter(r["type"] for r in table if r["split"] == split)
        assert counts == {t: N_EVENTS for t in ("TT", "TT_x", "TF", "FT", "FF")}
        assert stats[split]["events"] == N_EVENTS
    for r in table:
        assert r["label"] == ("TRUE" if r["type"] == "TT" else "FALSE")
        assert mu.TYPES[(r["is_ai"], r["text_fake"], r["is_mismatch"])] == r["type"]


def test_test_items_are_exactly_the_cross_test_items(built, rows_by_split):
    table, _ = built
    cross, _ = mc.build_cross(rows_by_split, seed=42)
    ours = [{k: r[k] for k in mc.FIELDS} for r in table if r["split"] in mc.TEST_SPLITS and r["is_mismatch"] == 0]
    assert ours == cross  # 문항 번호까지 같아서 기존 교차 시험 결과를 그대로 쓸 수 있다


def test_context_items_use_another_events_true_caption(built, rows_by_split):
    table, _ = built
    for split in SPLITS:
        rows = rows_by_split[split]
        items = [r for r in table if r["split"] == split and r["type"] == "TT_x"]
        assert all(r["item_id"].startswith(f"ctx-{split}-") for r in items)
        assert all(rows[r["image_row"]][1] == 0 and rows[r["text_row"]][1] == 0 for r in items)  # 진짜 사진 + 기사 글
        assert all(r["text_row"] != r["image_row"] for r in items)  # 다른 사건의 글
        real_rows = sorted(r["image_row"] for r in table if r["split"] == split and r["type"] == "TT")
        assert sorted(r["image_row"] for r in items) == real_rows  # 진짜 사진마다 한 번
        assert sorted(r["text_row"] for r in items) == real_rows  # 기사 글마다 한 번


def test_context_items_pick_similar_other_events(built, rows_by_split):
    table, stats = built
    for split in SPLITS:
        rows = rows_by_split[split]
        items = [r for r in table if r["split"] == split and r["type"] == "TT_x"]
        # 같은 주제 단어를 가진 비슷한 사건의 글이 붙어야 한다 (아무 글이나 붙이는 easy 방식이 아님)
        assert all(family(rows[r["image_row"]][0]) == family(rows[r["text_row"]][0]) for r in items)
        assert stats[split]["context_mean_sim"] > stats[split]["random_mean_sim"]
        assert stats[split]["context_random_fallback"] == 0


def test_validation_drops_events_without_normalized_photo(rows_by_split):
    n = N_EVENTS
    excluded = {3, n + 7}  # 사건 3의 AI 사진, 사건 7의 진짜 사진
    table, stats = mu.build_unified(rows_by_split, seed=42, val_exclude_rows=excluded)
    mu.verify_unified(table, rows_by_split)
    val = [r for r in table if r["split"] == mu.VAL_SPLIT]
    gone = {3, n + 3, 7, n + 7}  # 두 사건의 사진·글 모두
    assert not any(r["image_row"] in gone or r["text_row"] in gone for r in val)
    assert Counter(r["type"] for r in val) == {t: n - 2 for t in ("TT", "TT_x", "TF", "FT", "FF")}
    assert stats[mu.VAL_SPLIT]["events"] == n - 2 and stats[mu.VAL_SPLIT]["excluded_events"] == 2
    test_only = [r for r in table if r["split"] != mu.VAL_SPLIT]
    assert test_only == [r for r in mu.build_unified(rows_by_split, seed=42)[0] if r["split"] != mu.VAL_SPLIT]


def test_same_seed_same_table(built, rows_by_split):
    table, _ = built
    assert mu.build_unified(rows_by_split, seed=42)[0] == table


@pytest.mark.parametrize("break_it", [
    lambda r, rows: r.update(text_row=r["image_row"]),                       # 맥락 불일치인데 자기 글
    lambda r, rows: r.update(text_row=next(i for i, (_, lab) in enumerate(rows) if lab == 1)),  # 지어낸 글을 붙임
    lambda r, rows: r.update(label="TRUE"),                                   # 정답이 틀림
    lambda r, rows: r.update(type="TT"),                                      # 종류가 틀림
])
def test_verify_catches_broken_context_item(built, rows_by_split, break_it):
    table, _ = built
    broken = [dict(r) for r in table]
    victim = next(r for r in broken if r["type"] == "TT_x")
    break_it(victim, rows_by_split[victim["split"]])
    with pytest.raises(AssertionError):
        mu.verify_unified(broken, rows_by_split)


def test_verify_catches_difference_from_cross_test(built, rows_by_split):
    table, _ = built
    cross, _ = mc.build_cross(rows_by_split, seed=42)
    mu.verify_unified(table, rows_by_split, cross_reference=cross)
    changed = [dict(r) for r in cross]
    changed[0]["item_id"] = "cross-changed"
    with pytest.raises(AssertionError):
        mu.verify_unified(table, rows_by_split, cross_reference=changed)


def test_cli_writes_table_and_meta(tmp_path, rows_by_split):
    cross_path = tmp_path / "cross_test_pairs.csv"
    cross, _ = mc.build_cross(rows_by_split, seed=42)
    with open(cross_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=mc.FIELDS)
        writer.writeheader()
        writer.writerows(cross)
    (tmp_path / "cross_test_pairs.meta.json").write_text(json.dumps({"revision": "rev1"}), encoding="utf-8")
    photos = tmp_path / "ai_photos.csv"
    with open(photos, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "split", "normalized_path"])
        writer.writeheader()
        for row in range(2 * N_EVENTS):
            path = "" if row == 5 else f"normalized/validation/{row}.jpg"  # 사건 5의 AI 사진만 작음
            writer.writerow({"image_id": f"validation-{row:05d}", "split": "validation", "normalized_path": path})

    seen = {}

    def loader(revision):
        seen["revision"] = revision
        return rows_by_split, {}, revision

    out = tmp_path / "unified.csv"
    code = mu.main(["--out", str(out), "--cross", str(cross_path), "--photos", str(photos)], loader=loader)
    assert code == 0 and seen["revision"] == "rev1"  # 교차 시험 세트와 같은 데이터 버전
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == mu.FIELDS
    assert len(rows) == 5 * N_EVENTS * len(mc.TEST_SPLITS) + 5 * (N_EVENTS - 1)
    meta = json.loads((tmp_path / "unified.meta.json").read_text(encoding="utf-8"))
    assert meta["revision"] == "rev1" and meta["total_rows"] == len(rows)
    assert meta["counts"]["test"] == {t: N_EVENTS * len(mc.TEST_SPLITS) for t in ("TT", "TT_x", "TF", "FT", "FF")}
    assert meta["counts"]["validation"]["TT_x"] == N_EVENTS - 1
    assert meta["validation_excluded_rows"] == [5]
