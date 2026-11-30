# yumin 결과 — AI 사진 판정 + 글 판정

## 한눈에 보기

| 판정 | 가장 좋은 방법 | test 결과 | 웹 검색 |
|---|---|---|---|
| 사진이 AI인지 | **Community Forensics 384** (공개 모델, 학습 없이 그대로) | AUC **0.979**, 정확도 90.5% | 안 씀 |
| 글이 사실인지 | DeBERTa-v3 (말투로 판정, 참고용 기준점) | AUC 0.970, 정확도 87.4% | 안 씀 |
| 글이 사실인지 (RAG) | 위키백과 + Llama-3.1-8B | validation AUC 0.764 (test 아직 안 함) | 위키백과 |

- 모두 MiRAGeNews revision `b5a7e734…`, test1~5 (split마다 500개) 기준이에요.
- 임계값은 validation에서 한 번 정하고 모든 test에 그대로 썼어요.
- AUC는 임계값과 상관없이, AI·거짓 쪽에 더 높은 점수를 줄 확률이에요 (0.5 = 찍기, 1 = 완벽).
- 자세한 표: [metrics.md](metrics.md) (사진), [text_metrics.md](text_metrics.md) (글)

## 1. 사진 판정

### 결론

- **Community Forensics 384를 쓰는 게 좋아요.** 처음 보는 생성기(DALL-E 3, SDXL)와 SNS처럼 다시 압축한 사진에서도 잘 맞혀요.
- UnivFD(CLIP + 선형 헤드)를 MiRAGeNews train으로 재학습하면, test1(NYT)은 거의 100%가 나와요. 하지만 이건 **JPEG 압축 품질 차이**(진짜 약 61, Midjourney 75)를 보고 맞힌 거라 다른 출처에서는 무너져요.
- train에는 생성기가 Midjourney 하나뿐이에요. 그래서 이 데이터로 헤드만 다시 가르치는 방식은 일반화에 한계가 있어요.

### 사용한 모델

| 모델 | 무엇인지 | 우리 데이터로 학습? |
|---|---|---|
| UnivFD 공개 가중치 | CLIP ViT-L/14 + 선형 헤드 (ProGAN으로 학습된 공식 가중치) | 안 함 |
| UnivFD 재학습 헤드 | CLIP은 그대로, 선형 헤드만 train 10,000장으로 학습 | 헤드만 |
| UnivFD 보강 헤드 | 위와 같은데, 학습 때 JPEG 품질·크기를 무작위로 섞음 | 헤드만 |
| **Community Forensics 384** | CVPR 2025, 생성기 수천 개로 학습한 ViT-S (`OwensLab/commfor-model-384`) | **안 함** |

### test 평균 AUC

원본 = 받은 사진 그대로 · 맞춤 = 가운데 256 + JPEG 95 · SNS = 짧은 변 512 + JPEG 75로 다시 저장

| 방법 | 원본 | 맞춤 | SNS |
|---|---|---|---|
| UnivFD 공개 가중치 | 0.676 | 0.616 | 0.542 |
| UnivFD 재학습 헤드 | 0.701 | 0.875 | 0.806 |
| UnivFD 보강 헤드 | 0.687 | 0.782 | 0.760 |
| Community Forensics 224 | 0.948 | 0.914 | 0.931 |
| **Community Forensics 384** | **0.979** | **0.948** | **0.970** |

### Community Forensics 384, split별 (원본 사진)

| split | 생성기 | AUC | 정확도 @0.5 | 정확도 @0.0067 | 진짜를 AI로 오판 @0.0067 |
|---|---|---|---|---|---|
| test1 NYT | Midjourney | 0.985 | 69.0% | 93.6% | 3.6% |
| test2 BBC | DALL-E 3 | 0.996 | 96.0% | 93.6% | 12.0% |
| test3 CNN | DALL-E 3 | 0.991 | 94.2% | 88.6% | 22.4% |
| test4 BBC | SDXL | 0.972 | 78.0% | 91.0% | 12.8% |
| test5 CNN | SDXL | 0.951 | 78.6% | 85.8% | 23.2% |
| **평균** | | **0.979** | **83.2%** | **90.5%** | **14.8%** |

- **임계값 0.5**는 진짜를 AI로 오판하는 일이 거의 없어요 (1%). 대신 AI 사진의 1/3을 놓쳐요.
- **임계값 0.0067**(validation에서 정한 값)은 AI 사진을 96% 잡아요. 대신 BBC·CNN 진짜 사진의 12~23%를 AI로 봐요.
- 어느 쪽을 쓸지는 팀에서 정하면 돼요. 팩트체크에서 진짜를 가짜로 모는 게 더 위험하면 0.5가 나아요.

### 주의할 점

- Community Forensics의 학습 데이터에는 MiRAGeNews·NYT·BBC·CNN 사진이 없어요. DALL-E 3와 Midjourney는 학습에 없어요. 다만 **SDXL 계열은 학습에 들어 있어요.** 그래서 test4·5는 "처음 보는 생성기"가 아니에요.
- 진짜 사진 일부는 LAION에서 왔어요. 그 안에 뉴스 사진이 있는지는 확인하지 않았어요.
- 대표 파일 `ai_photos.csv`는 아직 UnivFD 재학습 헤드(맞춤 사진) 결과예요. Community Forensics로 바꿀지와 임계값은 나중에 정해요. 판정 파일은 `commfor/preds_commfor384_*.csv`에 있어요.

## 2. 글 판정

### 결론

- **DeBERTa는 말투만 보고도 AUC 0.97이 나와요.** GPT-4가 지어낸 글에 문체 티가 나기 때문이에요. 사실을 확인한 게 아니에요.
  - BBC 기사 글의 38~40%를 거짓으로 잘못 봐요 (train이 NYT 글뿐이라).
  - 사람이 쓴 거짓 글이나 진짜 기사를 살짝 고친 글에는 통하기 어려워요. 그래서 기준점으로만 써요.
- **무료 RAG(위키백과 + Llama 8B)는 검색을 붙이면 오히려 떨어졌어요.** 위키백과에는 기사 속 구체적인 사실(누가, 몇 명)이 거의 없어요.
- 좋은 RAG에는 **실제 뉴스 기사를 찾는 검색**이 필요해요. 다음에는 Guardian·NYT 무료 API로 시험할 예정이에요.

### DeBERTa-v3-base (train 글 10,000개로 미세조정, 임계값 0.4219)

| split | AUC | 정확도 | 기사 글을 거짓으로 오판 |
|---|---|---|---|
| test1 NYT | 0.993 | 96.6% | 4.8% |
| test2 BBC | 0.964 | 80.4% | 38.0% |
| test3 CNN | 0.969 | 90.6% | 14.4% |
| test4 BBC | 0.966 | 79.6% | 40.0% |
| test5 CNN | 0.970 | 90.0% | 14.4% |
| **전체** | **0.970** | **87.4%** | **22.3%** |

### RAG 설정 비교 (validation 300개, test는 아직 안 함)

| 방법 | AUC |
|---|---|
| Llama 8B, 검색 없이 | 0.801 |
| Llama 8B + 위키백과 | 0.764 |
| Llama 8B + 위키백과 + "사실 먼저 비교 후 판정" | 0.678 |
| (같은 300개) DeBERTa | 0.969 |

- Gemini 3.8 Flash도 시험했어요. 하지만 무료 키는 하루 20번 안팎이고, 검색 기능(grounding)은 쓸 수 없었어요 (429).
- 정답이 그대로 있는 사이트(MiRAGeNews 데이터셋·코드·논문 페이지)는 검색 결과에서 걸러요.

## 폴더

| 폴더·파일 | 내용 |
|---|---|
| [metrics.md](metrics.md) | 사진 판정 전체 표와 해석 |
| [text_metrics.md](text_metrics.md) | 글 판정 전체 표와 해석 |
| `ai_photos.csv` | 사진 대표 판정 (지금은 UnivFD 재학습 헤드, 맞춤 사진) |
| `univfd/` | UnivFD 특징 추출·헤드 학습·평가 코드와 결과 |
| `commfor/` | Community Forensics 평가 코드와 결과 |
| `text_check/` | DeBERTa, Gemini, 위키백과 RAG 코드와 결과 |

데이터(`data/`)와 API 키(`.env`)는 깃에 올리지 않아요.
