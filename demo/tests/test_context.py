"""3단계 맥락 모듈: CLIP 전처리·글 토큰·코사인 유사도가 평가 때와 같은지."""
from __future__ import annotations

import csv
import sys

import numpy as np
from PIL import Image

from conftest import FIXTURES, REPO
from engine import context


def test_preprocess_matches_evaluation_code():
    """평가에 쓴 results/장성준/univfd.py의 CLIP 전처리와 같은 값."""
    sys.path.insert(0, str(REPO / "results" / "장성준"))
    import univfd

    rng = np.random.default_rng(5)
    img = Image.fromarray(rng.integers(0, 256, (300, 520, 3), dtype=np.uint8))
    assert np.allclose(context.preprocess(img), univfd.preprocess(img), atol=1e-6)


def test_caption_spaces_are_normalized():
    assert context.norm("  a\n b\t c ") == "a b c"


def test_mismatch_rule_uses_strictly_lower_than_threshold():
    """평가 규칙: 코사인 < 기준값이면 다른 사건(불일치), 같으면 일치."""
    assert context.is_mismatch(0.2359, 0.236)
    assert not context.is_mismatch(0.236, 0.236)


def test_cosine_matches_evaluation(photos_dir):
    """원본 사진·글의 코사인이 통일 평가 때 기록한 값과 같다 (평가는 OpenVINO bf16이라 0.01까지 허용)."""
    items = {r["item_id"]: r for r in csv.DictReader(open(photos_dir / "unified_test.csv", encoding="utf-8"))}
    rows = list(csv.DictReader(open(FIXTURES / "clip_reference.csv", encoding="utf-8")))
    matcher = context.ClipMatcher()
    for r in rows:
        item = items[r["item_id"]]
        with Image.open(photos_dir / item["image_path"]) as im:
            cos = matcher.cosine(im, item["text"])
        assert abs(cos - float(r["cosine"])) < 0.01, (r["item_id"], cos, r["cosine"])
