"""1단계 사진 진위: Community Forensics 384 (CommFor)로 AI 생성 사진인지 점수를 낸다.

평가(통일 평가 세트 Exp 4·5)와 같은 방식이다.
- 정규화: 사진을 줄이거나 늘리지 않고 256×256을 잘라 JPEG(품질 95)로 다시 저장한다
  (팀 데이터 준비 코드 prepare_ai_photos.py와 같다. 진짜·AI 사진의 파일 형식 차이로 맞히는 지름길을 막는다).
  자를 곳: Exp 4는 가운데(center), Exp 5는 사진 가운데 60% 안에서 무늬가 가장 많은 곳(texture,
  실험 코드 results/장성준/commfor_texture.py와 같은 규칙).
- 전처리: 짧은 변을 440으로 늘리고 가운데 384×384, ImageNet 평균·표준편차로 정규화
  (공식 평가 코드의 torchvision Resize(440) + CenterCrop(384)와 같다).
- 모델: OwensLab/commfor-model-384 (ViT-S/16, 입력 384, MIT 라이선스) 가중치를 받아 numpy로 계산한다.
  torch 없이 돌아가며, 공식 코드로 낸 평가 점수와 같은 값이 나오는지 tests/test_photo.py에서 확인한다.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

CROP = 256           # 정규화: 자르는 크기
SEARCH = 0.6         # Exp 5: 조각을 고르는 범위 (가로·세로 각각 가운데 60%, 가장자리 로고·글자는 빼려고)
STRIDE = 16          # Exp 5: 조각을 옮기는 간격 (px)
JPEG_QUALITY = 95    # 정규화: 다시 저장하는 JPEG 품질
RESIZE = 440         # 전처리: 짧은 변 크기
SIZE = 384           # 전처리: 가운데 자르는 크기 (모델 입력)
PATCH = 16
HEADS = 6
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_REPO = "OwensLab/commfor-model-384"


def laplacian(gray: np.ndarray) -> np.ndarray:
    """라플라시안 절댓값 (4방향, 테두리 1px은 0)."""
    g = np.asarray(gray, dtype=np.float64)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return lap


def axis_starts(d: int, size: int = CROP, keep: float = SEARCH, stride: int = STRIDE) -> list[int]:
    """한 축에서 조각이 시작할 수 있는 자리. 가운데 keep 비율 안, stride 간격, 가운데 자리와 끝자리 포함."""
    center = (d - size) // 2
    lo = int(round(d * (1 - keep) / 2))
    hi = d - lo - size
    if hi < lo:
        return [center]
    starts = set(range(lo, hi + 1, stride)) | {hi}
    if lo <= center <= hi:
        starts.add(center)
    return sorted(starts)


def texture_box(gray: np.ndarray, size: int = CROP) -> tuple[int, int] | None:
    """무늬(라플라시안 절댓값 평균)가 가장 큰 조각의 (left, top). 같으면 가운데에 가까운 곳. 작으면 None."""
    h, w = gray.shape
    if min(h, w) < size:
        return None
    ii = np.zeros((h + 1, w + 1))
    ii[1:, 1:] = laplacian(gray).cumsum(0).cumsum(1)
    ys = np.array(axis_starts(h, size))[:, None]
    xs = np.array(axis_starts(w, size))[None, :]
    sums = ii[ys + size, xs + size] - ii[ys, xs + size] - ii[ys + size, xs] + ii[ys, xs]
    cy, cx = (h - size) // 2, (w - size) // 2
    best = sums.max()
    tied = np.argwhere(sums >= best - 1e-9 * max(1.0, abs(best)))
    i, j = tied[int(np.argmin([(int(ys[a, 0]) - cy) ** 2 + (int(xs[0, b]) - cx) ** 2 for a, b in tied]))]
    return int(xs[0, j]), int(ys[i, 0])


def crop_for_model(img: Image.Image, mode: str = "center") -> tuple[Image.Image, dict]:
    """모델에 넣을 256×256 조각(JPEG 95)과 그 자리(원본 사진 좌표, 화면의 노란 상자용).

    mode: center(Exp 4, 가운데) | texture(Exp 5, 무늬가 가장 많은 곳).
    256px보다 작은 사진은 짧은 변을 256으로 늘린 뒤 고른다 (평가에선 빠졌던 크기, 직접 입력용).
    """
    if mode not in ("center", "texture"):
        raise ValueError(f"자르는 방식은 center 또는 texture예요: {mode}")
    rgb = img.convert("RGB")
    w, h = rgb.size
    s = 1
    if min(w, h) < CROP:
        s = CROP / min(w, h)
        rgb = rgb.resize((max(CROP, round(w * s)), max(CROP, round(h * s))), Image.BICUBIC)
        w, h = rgb.size
    if mode == "texture":
        left, top = texture_box(np.asarray(rgb.convert("L"), dtype=np.float32))
    else:
        left, top = (w - CROP) // 2, (h - CROP) // 2
    buf = io.BytesIO()
    rgb.crop((left, top, left + CROP, top + CROP)).save(buf, format="JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    with Image.open(buf) as out:
        crop = out.convert("RGB")
    box = {"left": left / s if s != 1 else left, "top": top / s if s != 1 else top,
           "size": CROP / s if s != 1 else CROP, "mode": mode}
    return crop, box


def normalize(img: Image.Image) -> Image.Image:
    """가운데 256×256 + JPEG 95로 형식·크기를 맞춘 사진 (Exp 4). 256px보다 작으면 짧은 변을 256으로 늘린 뒤 자른다."""
    return crop_for_model(img, "center")[0]


def preprocess(img: Image.Image) -> np.ndarray:
    """정규화된 사진 → 모델 입력 (1, 3, 384, 384)."""
    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        size = (RESIZE, int(RESIZE * h / w))
    else:
        size = (int(RESIZE * w / h), RESIZE)
    img = img.resize(size, Image.BILINEAR)
    left, top = int(round((size[0] - SIZE) / 2.0)), int(round((size[1] - SIZE) / 2.0))
    arr = np.asarray(img.crop((left, top, left + SIZE, top + SIZE)), dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def erf(x: np.ndarray) -> np.ndarray:
    """오차함수 (W. J. Cody 계열 유리 근사, 최대 오차 1.2e-7). numpy에는 erf가 없어서 직접 계산한다."""
    x = np.asarray(x, dtype=np.float64)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (
            -0.82215223 + t * 0.17087277))))))))
    r = 1.0 - t * np.exp(poly)
    return np.where(x >= 0, r, -r)


def gelu(x: np.ndarray) -> np.ndarray:
    """정확한 GELU (torch nn.GELU 기본값과 같은 erf 버전). float64로 계산해 돌려준다."""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def sigmoid(z: float) -> float:
    z = float(z)
    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    e = np.exp(z)
    return float(e / (1.0 + e))


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class CommForDetector:
    """CommFor 384 (timm vit_small_patch16_384 + 1개짜리 출력층). 점수가 클수록 AI 사진."""

    def __init__(self, weights_path: str | None = None):
        from safetensors.numpy import load_file
        if weights_path is None:
            from huggingface_hub import hf_hub_download
            weights_path = hf_hub_download(MODEL_REPO, "model.safetensors")
        raw = load_file(weights_path)
        self.w = {k.removeprefix("vit."): v.astype(np.float32) for k, v in raw.items()}
        self.depth = len({k.split(".")[1] for k in self.w if k.startswith("blocks.")})
        self.dim = self.w["cls_token"].shape[-1]

    def logit(self, x: np.ndarray) -> float:
        """모델 입력 (1, 3, 384, 384) → 로짓 (시그모이드 전)."""
        W, dim = self.w, self.dim
        _, c, h, w = x.shape
        gh, gw = h // PATCH, w // PATCH
        patches = x.reshape(c, gh, PATCH, gw, PATCH).transpose(1, 3, 0, 2, 4).reshape(gh * gw, c * PATCH * PATCH)
        tok = patches @ W["patch_embed.proj.weight"].reshape(dim, -1).T + W["patch_embed.proj.bias"]
        tok = np.concatenate([W["cls_token"][0], tok], axis=0) + W["pos_embed"][0]
        n, hd = tok.shape[0], dim // HEADS
        for i in range(self.depth):
            b = f"blocks.{i}."
            y = layer_norm(tok, W[b + "norm1.weight"], W[b + "norm1.bias"])
            qkv = (y @ W[b + "attn.qkv.weight"].T + W[b + "attn.qkv.bias"]).reshape(n, 3, HEADS, hd).transpose(1, 2, 0, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = softmax((q @ k.transpose(0, 2, 1)) * (hd ** -0.5))
            y = (att @ v).transpose(1, 0, 2).reshape(n, dim)
            tok = tok + y @ W[b + "attn.proj.weight"].T + W[b + "attn.proj.bias"]
            y = layer_norm(tok, W[b + "norm2.weight"], W[b + "norm2.bias"])
            y = gelu(y @ W[b + "mlp.fc1.weight"].T + W[b + "mlp.fc1.bias"]).astype(np.float32)
            tok = tok + y @ W[b + "mlp.fc2.weight"].T + W[b + "mlp.fc2.bias"]
        cls = layer_norm(tok[:1], W["norm.weight"], W["norm.bias"])[0]
        return float(cls.astype(np.float64) @ W["head.weight"][0].astype(np.float64) + float(W["head.bias"][0]))

    def logit_normalized(self, img: Image.Image) -> float:
        """이미 정규화된 사진(256×256 JPEG) → 로짓."""
        return self.logit(preprocess(img))

    def score_normalized(self, img: Image.Image) -> float:
        return sigmoid(self.logit_normalized(img))

    def score(self, img: Image.Image) -> float:
        """원본 사진 → 정규화 → AI 점수 (0~1)."""
        return self.score_normalized(normalize(img))
