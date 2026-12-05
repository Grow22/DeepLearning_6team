"""1단계 사진 모듈: 정규화·전처리·CommFor 점수가 평가 때와 같은지."""
from __future__ import annotations

import csv
import io
import math
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import FIXTURES, REPO
from engine import photo


def random_image(w: int, h: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_normalize_matches_team_data_preparation(tmp_path):
    """같은 사진을 넣으면 팀 데이터 준비 코드(prepare_ai_photos.py)가 만든 정규화 사진과 픽셀까지 같다."""
    sys.path.insert(0, str(REPO / "data_preparation" / "ai_photos"))
    import prepare_ai_photos

    data = png_bytes(random_image(640, 480))
    target = tmp_path / "normalized.jpg"
    assert prepare_ai_photos.normalize_image(data, target)
    with Image.open(target) as ref:
        expected = np.asarray(ref.convert("RGB"))
    ours = photo.normalize(Image.open(io.BytesIO(data)))
    assert ours.size == (256, 256)
    assert np.array_equal(np.asarray(ours), expected)


def test_normalize_small_photo_is_enlarged_to_256():
    """256px보다 작은 사진(평가에선 빠졌던 사진)도 직접 입력에선 늘려서 256x256으로 만든다."""
    out = photo.normalize(random_image(200, 120))
    assert out.size == (256, 256)


def test_preprocess_is_resize_440_then_center_384():
    """torchvision Resize(440) + CenterCrop(384) + ImageNet 정규화와 같은 값."""
    img = Image.new("RGB", (256, 256), (255, 0, 0))
    x = photo.preprocess(img)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert np.allclose(x[0, 0], (1 - 0.485) / 0.229, atol=1e-5)
    assert np.allclose(x[0, 1], (0 - 0.456) / 0.224, atol=1e-5)


def test_preprocess_crop_offsets_follow_torchvision_rounding():
    """가로가 긴 사진: 짧은 변 440, 긴 변 int(440*w/h), 가운데 자르기는 int(round(...))."""
    img = random_image(300, 256, seed=3)
    resized = img.resize((int(440 * 300 / 256), 440), Image.BILINEAR)
    left, top = int(round((resized.width - 384) / 2.0)), int(round((resized.height - 384) / 2.0))
    arr = np.asarray(resized.crop((left, top, left + 384, top + 384)), dtype=np.float32) / 255.0
    expected = ((arr - photo.MEAN) / photo.STD).transpose(2, 0, 1)
    assert np.allclose(photo.preprocess(img)[0], expected, atol=1e-6)


def test_gelu_erf_is_exact_enough():
    xs = np.linspace(-6, 6, 2001)
    exact = np.array([0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in xs])
    assert np.max(np.abs(photo.gelu(xs) - exact)) < 1e-6


def test_sigmoid_is_stable_for_large_logits():
    assert photo.sigmoid(1000.0) == pytest.approx(1.0)
    assert photo.sigmoid(-1000.0) == pytest.approx(0.0, abs=1e-300)


def test_commfor_scores_match_colab_reference(photos_dir):
    """numpy로 계산한 CommFor 점수가 공식 코드(Colab GPU)로 낸 평가 점수와 같다.

    로짓으로 비교한다 (차이 0.01 미만). 점수가 1에 아주 가까우면 Colab 쪽 float32 시그모이드 자체가
    거칠어서(1 근처 간격 6e-8) 0.1까지 허용한다.
    """
    rows = list(csv.DictReader(open(FIXTURES / "commfor_reference.csv", encoding="utf-8")))
    detector = photo.CommForDetector()
    for r in rows:
        with Image.open(photos_dir / r["normalized_path"]) as im:
            ours = detector.logit_normalized(im)
        ref = float(r["score"])
        tol = 0.01 if ref < 0.9999 else 0.1
        assert abs(ours - math.log(ref / (1 - ref))) < tol, (r["image_id"], photo.sigmoid(ours), ref)


# ---------------------------------------------------------------------------
# Exp 5: 무늬가 가장 많은 조각 (결과는 실험 코드 results/장성준/commfor_texture.py와 같아야 한다)
# ---------------------------------------------------------------------------
def gray_with_noise(w: int, h: int, left: int, top: int, width: int, height: int) -> np.ndarray:
    g = np.full((h, w), 128.0, dtype=np.float32)
    g[top:top + height, left:left + width] = np.random.default_rng(0).uniform(0, 255, (height, width))
    return g


def test_texture_box_goes_to_the_detailed_part_but_not_to_the_borders():
    left, top = photo.texture_box(gray_with_noise(1024, 1024, 493, 301, 256, 256))
    assert abs(left - 493) < photo.STRIDE and abs(top - 301) < photo.STRIDE
    left, top = photo.texture_box(gray_with_noise(1024, 576, 10, 500, 300, 70))  # 왼쪽 아래 로고 자리
    assert top + 256 <= round(576 * 0.8) and left >= round(1024 * 0.2)


def test_texture_box_keeps_a_short_axis_centered_and_a_flat_photo_at_the_center():
    left, top = photo.texture_box(gray_with_noise(600, 330, 330, 0, 200, 60))
    assert top == (330 - 256) // 2
    assert photo.texture_box(np.full((619, 1100), 9.0, dtype=np.float32)) == ((1100 - 256) // 2, (619 - 256) // 2)


def test_center_mode_is_exactly_the_old_normalization():
    img = random_image(640, 480, seed=5)
    crop, box = photo.crop_for_model(img, "center")
    assert np.array_equal(np.asarray(crop), np.asarray(photo.normalize(img)))
    assert box == {"left": 192, "top": 112, "size": 256, "mode": "center"}


def test_texture_mode_reports_the_box_in_original_photo_pixels():
    rgb = np.full((480, 900, 3), 120, dtype=np.uint8)
    rgb[200:456, 520:776] = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    crop, box = photo.crop_for_model(Image.fromarray(rgb), "texture")
    assert crop.size == (256, 256) and box["mode"] == "texture" and box["size"] == 256
    assert box["left"] + 256 <= round(900 * 0.8) and box["left"] > (900 - 256) // 2  # 오른쪽 무늬 쪽으로 감
    # 256보다 작은 사진은 늘려서 고르고, 자리는 원래 사진 크기로 돌려서 알려 준다
    small, sbox = photo.crop_for_model(random_image(200, 120, seed=4), "texture")
    assert small.size == (256, 256) and sbox["size"] == pytest.approx(120) and sbox["top"] == pytest.approx(0)


def test_unknown_crop_mode_is_an_error():
    with pytest.raises(ValueError):
        photo.crop_for_model(random_image(300, 300), "corner")


def test_texture_crop_matches_the_exp5_evaluation(photos_dir):
    """실제 시험 사진 12장: 실험 코드가 고른 조각 자리와 점수가 시연 프로그램과 같다 (Exp 5 평가와 같은 판정)."""
    rows = list(csv.DictReader(open(FIXTURES / "texture_reference.csv", encoding="utf-8")))
    detector = photo.CommForDetector()
    for r in rows:
        with Image.open(photos_dir / r["image_path"]) as im:
            crop, box = photo.crop_for_model(im, "texture")
        assert (box["left"], box["top"]) == (int(r["left"]), int(r["top"])), r["image_id"]
        assert detector.score_normalized(crop) == pytest.approx(float(r["score"]), rel=1e-4), r["image_id"]
