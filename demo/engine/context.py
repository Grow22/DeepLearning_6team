"""3단계 맥락: CLIP ViT-L/14로 사진과 글이 같은 사건을 말하는지 본다.

평가(통일 평가 세트 Exp 4)와 같은 방식이다.
- 사진은 원본을 쓴다 (정규화 사진은 가운데 256×256만 남아 글과 맞춰 볼 내용이 잘린다).
- 사진 특징과 글 특징의 코사인 유사도가 기준값보다 낮으면 다른 사건(불일치)으로 본다.
- 모델: Xenova/clip-vit-large-patch14 (OpenAI CLIP ViT-L/14를 ONNX로 바꾼 것), onnxruntime으로 계산 (torch 불필요).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

MODEL_REPO = "Xenova/clip-vit-large-patch14"
SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)  # CLIP 전처리 값
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
MAX_TOKENS = 77   # CLIP이 읽는 글 길이 (넘으면 뒷부분은 잘린다)
PAD_ID = 49407


def norm(text: str) -> str:
    return " ".join(text.split())


def preprocess(img: Image.Image) -> np.ndarray:
    """CLIP 기본 전처리: 짧은 변을 224로 줄이고 가운데 224×224를 잘라 정규화한다. 결과 (3, 224, 224)."""
    img = img.convert("RGB")
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    arr = np.asarray(img.crop((left, top, left + SIZE, top + SIZE)), dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


def is_mismatch(cosine: float, threshold: float) -> bool:
    """평가 규칙: 유사도 < 기준값이면 다른 사건."""
    return cosine < threshold


class ClipMatcher:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        providers = ["CPUExecutionProvider"]
        self.vision = ort.InferenceSession(hf_hub_download(MODEL_REPO, "onnx/vision_model.onnx"), providers=providers)
        self.text = ort.InferenceSession(hf_hub_download(MODEL_REPO, "onnx/text_model.onnx"), providers=providers)
        self.tok = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
        self.tok.enable_truncation(max_length=MAX_TOKENS)
        self.tok.enable_padding(length=MAX_TOKENS, pad_id=PAD_ID, pad_token="<|endoftext|>")

    def image_embed(self, img: Image.Image) -> np.ndarray:
        x = preprocess(img)[None]
        return np.asarray(self.vision.run(["image_embeds"], {"pixel_values": x})[0][0], dtype=np.float32)

    def text_embed(self, text: str) -> np.ndarray:
        ids = np.array([self.tok.encode(norm(text)).ids], dtype=np.int64)
        return np.asarray(self.text.run(["text_embeds"], {"input_ids": ids})[0][0], dtype=np.float32)

    def cosine(self, img: Image.Image, text: str) -> float:
        a, b = self.image_embed(img), self.text_embed(text)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
