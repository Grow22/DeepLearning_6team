# 뉴스 진위 판별 · Multimodal Misinformation Detection

경북대학교 2026-2학기 딥러닝 (이재협 교수) · 6팀

사진과 캡션으로 이루어진 뉴스가 진짜인지 판별한다. 가짜 뉴스는 세 가지 방식으로 만들어진다.
**AI가 만든 사진**, **사실과 다른 캡션**, 그리고 **실제 사진에 다른 사건의 캡션을 붙인 것**이다.
우리 팀은 이 세 가지를 하나씩 검사하는 3단계 파이프라인을 만들고,
멀티모달 LLM 하나에 사진과 캡션을 그대로 넣는 Baseline(Qwen3-VL-2B)과 비교했다.

> **결과 요약** · 통일 평가 세트 test 6,250문항에서 Baseline 대비
> Accuracy 79.60 → **85.10**, Balanced Accuracy 53.92 → **71.94**,
> 실제 뉴스를 가짜로 보는 비율(FPR) 88.88 → **50.00**

## 최종 모델 (Exp 5)

```mermaid
flowchart LR
    IN["뉴스<br/>사진 + 캡션"] --> S1["1 AI 생성 이미지 탐지<br/>Community Forensics 384"]
    IN --> S2["2 텍스트 사실 검증<br/>Claude Haiku 5.5 + 웹 검색"]
    S1 -- 통과 --> S3["3 이미지–텍스트 정합성<br/>CLIP ViT-L/14"]
    S2 -- 통과 --> S3
    S3 -- 일치 --> T["TRUE"]
    S1 -- 탐지 --> F["FALSE"]
    S2 -- 탐지 --> F
    S3 -- 불일치 --> F
```

1·2단계를 동시에 돌리고, 둘 다 통과한 뉴스만 3단계로 보낸다. 하나라도 걸리면 FALSE다.

| 단계 | 모델 | FALSE 기준 |
|---|---|---|
| 1 AI 생성 이미지 탐지 | Community Forensics 384 (추가 학습 없음) | AI 점수 ≥ 2.92×10⁻⁴ |
| 2 텍스트 사실 검증 | Claude Haiku 5.5 + 웹 검색 (최대 2회) | 거짓 확률 ≥ 0.5 |
| 3 이미지–텍스트 정합성 | CLIP ViT-L/14 | 코사인 유사도 < 0.236 |

- **1단계:** 사진 가운데 60% 안에서 텍스처가 가장 풍부한 256×256 패치를 줄이지 않고 넣는다. 파일 형식·크기 차이로 맞히는 지름길을 막기 위해서다.
- **2단계:** 원 기사를 찾아 누가·무엇을·언제·어디서·숫자를 캡션과 대조한다.
- **3단계:** 원본 사진과 캡션의 코사인 유사도로 같은 사건인지 본다. 한국어 캡션은 영어로 번역해 비교한다.
- 임계값은 모두 validation에서 한 번 정하고 test에 그대로 썼다.

## 결과

![Baseline(Qwen3-VL-2B)과 제안 모델(Exp 5)의 전체 지표와 뉴스 종류별 정확도 비교](assets/baseline_comparison.png)

**통일 평가 세트 test 6,250문항** (양성 = FALSE)

| 지표 | 항상 FALSE (참고) | Baseline (Qwen3-VL-2B) | **제안 모델 (Exp 5)** |
|---|---:|---:|---:|
| Accuracy | 80.00 | 79.60 | **85.10** |
| Precision | 80.00 | 81.32 | **88.25** |
| Recall | 100.00 | 96.72 | 93.88 |
| F1 | 88.89 | 88.35 | **90.98** |
| Balanced Accuracy | 50.00 | 53.92 | **71.94** |
| FPR (낮을수록 좋음) | 100.00 | 88.88 | **50.00** |

**뉴스 종류별 정확도** (종류마다 1,250문항)

| 종류 | 사진 | 캡션 | Baseline | **Exp 5** |
|---|---|---|---:|---:|
| TT 실제 뉴스 | 실제 | 사실 | 11.12 | **50.00** |
| TT_x 맥락 불일치 | 실제 | 다른 사건의 사실 캡션 | **98.08** | 91.20 |
| TF 거짓 텍스트 | 실제 | 거짓 | **97.84** | 89.60 |
| FT AI 이미지 | AI 생성 | 사실 | 93.44 | **95.76** |
| FF 둘 다 가짜 | AI 생성 | 거짓 | 97.52 | **98.96** |

- 시험 세트의 80%가 FALSE라서, 모든 문항을 FALSE라고만 답해도 Accuracy가 80%다. 그래서 Balanced Accuracy와 FPR을 함께 본다.
- Baseline은 거의 모든 뉴스를 FALSE라고 답한다. 실제 뉴스의 88.88%를 가짜로 보고, F1은 항상 FALSE보다도 낮다.
- Exp 5는 가짜를 놓치는 비율(FNR)을 6.12%로 낮게 유지하면서, 실제 뉴스를 가짜로 보는 비율(FPR)을 50.00%로 줄였다. 남은 약점도 이 FPR이다.

**실험별로 바꾼 것** (같은 평가 세트, 자세한 내용은 [`univfd-claude-experiment` 브랜치 보고서](https://github.com/Grow22/DeepLearning_6team/tree/univfd-claude-experiment))

| Exp | 바꾼 것 | 결과 |
|---|---|---|
| 1&nbsp;→&nbsp;2 | 3단계 정합성(CLIP)을 넣음 | 맥락 불일치(TT_x) 탐지 48.48% → 93.76% |
| 2&nbsp;→&nbsp;3 | 2단계 웹 검색을 끔 | 거짓 텍스트(TF) 정확도 91.92% → 84.48%. 검색이 거짓 캡션을 더 잡는다. |
| 2&nbsp;→&nbsp;4 | 1단계 사진 모델 UnivFD → Community Forensics | FPR 60.32% → 54.48% |
| 4&nbsp;→&nbsp;5 | 1단계 패치를 중앙 → 텍스처가 가장 풍부한 곳으로 | FPR 54.48% → 50.00%, F1 90.60% → 90.98% (최고) |
| 5&nbsp;→&nbsp;6 | 1단계 패치를 1개 → 5개 평균으로 | FPR 50.00% → 56.08%로 나빠짐. 그래서 Exp 5를 최종 모델로 둠 |

## 데이터

[MiRAGeNews](https://huggingface.co/datasets/anson-huang/mirage-news)의 뉴스 사진·캡션과 AI 생성 사진·거짓 캡션으로
팀 공통 **통일 평가 세트**를 만들었다. 위 표의 다섯 종류를 섞은 test 6,250문항, validation 5,860문항이다.
사진은 라이선스 표시가 없어 저장소에 올리지 않았다. 아래 명령을 실행하면 각자 컴퓨터의 `data/`에 받아진다.
자세한 구성은 [data_preparation/README.md](data_preparation/README.md)에 있다.

```bash
pip install huggingface_hub pyarrow pillow
python data_preparation/prepare_all.py
```

## 시연

최종 모델을 웹 화면에서 단계별로 보여 주는 시연 프로그램이다. 노트북 CPU로 돌아간다.

```bash
pip install -r demo/requirements.txt
python demo/app.py --key-file 키파일경로.txt    # 브라우저에서 http://127.0.0.1:8765
```

- 실행 방법과 구성: [demo/README.md](demo/README.md)
- 발표용 맥북 준비와 시연 순서: [presentation/README.md](presentation/README.md)

## 팀원별 실험

팀원마다 각자 고른 방법으로 같은 데이터를 판정하고 결과를 비교했다. 실험 보고서는 각자의 브랜치에, 결과 파일은 `results/` 아래 각자 폴더에 있다.

- **장성준** · 통일 평가 세트, 최종 파이프라인 Exp 1–6, 시연 프로그램
  → [실험 보고서](https://github.com/Grow22/DeepLearning_6team/tree/univfd-claude-experiment) · [results/장성준](results/장성준) · [demo](demo)
- **우유민** · 사진 판정 모델 비교(UnivFD·Community Forensics), RAG 텍스트 판정, 정합성 판정, 파이프라인 결합
  → [results/yumin](results/yumin)
- **정한결** · CoDE 사진 판정, Exa 웹 검색 캡션 검증, Jina CLIP v2 정합성
  → [results/정한결](results/정한결)
- **최영록** · MobileNetV2 사진 판정, 사진–캡션 짝 판정
  → [results/최영록](results/최영록)
- **남규민** · Baseline: Qwen3-VL-2B 단독 판정, RAG·GenD 결합 비교
  → [실험 보고서](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment)

## 저장소 구조

```
DeepLearning_6team/
├─ data_preparation/   데이터 받기, 평가 세트 만들기 (사진은 실행하면 data/에 받아짐)
├─ results/            팀원별 실험 결과
├─ demo/               시연 프로그램 (FastAPI 웹 화면)
├─ presentation/       발표 시연 가이드 (맥북)
└─ assets/             README 그림 (make_figures.py로 다시 만듦)
```

`data/`(받은 사진), API 키, 모델 가중치는 깃에 올리지 않는다.

## 참고

- 데이터: [MiRAGeNews](https://huggingface.co/datasets/anson-huang/mirage-news)
- 1단계: [Community Forensics](https://github.com/JeongsooP/Community-Forensics) (CVPR 2025)
- 3단계: [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) (시연은 ONNX 변환본 [Xenova/clip-vit-large-patch14](https://huggingface.co/Xenova/clip-vit-large-patch14))
