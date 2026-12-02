# AI 사진 판별: UnivFD 기준 점수 (yumin)

- **테스트 데이터로 낸 결과인가요?** 네. test1~5 (split마다 진짜 250 + AI 250). 표의 validation 줄은 참고용이에요.
- **웹 검색을 썼나요?** 아니요. 사진만 봐요.
- **데이터**: MiRAGeNews revision `b5a7e734850b4ec623ddee018a1d9e097fe248ef` (2026-11-26 실행, RTX A6000 1장)
- **대표 결과 파일**: `ai_photos.csv` = 재학습 헤드 + 형식 맞춘 사진 (test 2,500장, `pred` 0 진짜 / 1 AI, `score` AI일 가능성 0~1)

## 방법

UnivFD (Ojha et al., CVPR 2023, [공식 코드](https://github.com/WisconsinAIVision/UniversalFakeDetect)) = CLIP ViT-L/14 이미지 특징(768차원) + 선형 헤드.

| 이름 | 헤드 | 임계값 |
|---|---|---|
| **공개 가중치** | 공식 `fc_weights.pth` (ProGAN으로 학습) 그대로. MiRAGeNews 학습 없음 | 0.5 (공식 기본값) |
| **재학습 헤드** | CLIP은 그대로 두고 선형 헤드만 train(원본 사진 10,000장)으로 다시 학습. Adam, lr 1e-3, batch 64, 10 epochs, BCE, seed 0 | 원본 validation에서 정확도가 가장 높은 값 **0.5864** 하나를 정해 모든 test에 똑같이 적용 |

- 전처리는 공식 테스트와 같아요: 가운데 224×224 자르기 (크기 변경 없음) → CLIP 정규화.
- CLIP 특징은 한 번만 뽑아서 캐싱했어요 (`data/ai_photos/features/`, fp16, 깃에 없음).
- **원본** = `image_path`, **맞춤** = `normalized_path` (가운데 256×256 + JPEG 95). 모든 test 사진은 맞춘 사진이 있어요.
- 정답(label)은 헤드 학습(train), 임계값 정하기(validation), 채점(test)에만 썼어요.
- FPR = 진짜를 AI로 판정한 비율, TPR = AI를 AI로 맞힌 비율.

## 결과 (test 평균)

| 방법 | AUC 원본 | AUC 맞춤 | 정확도 원본 | 정확도 맞춤 | FPR 원본 | FPR 맞춤 |
|---|---|---|---|---|---|---|
| 공개 가중치 @0.5 | 0.676 | 0.616 | 0.550 | 0.526 | 0.028 | 0.022 |
| 재학습 헤드 @0.5864 | 0.701 | **0.875** | 0.644 | **0.758** | 0.466 | **0.147** |

### 공개 가중치 (임계값 0.5)

| split | AUC 원본 | AUC 맞춤 | 정확도 원본 | 정확도 맞춤 | FPR 원본 | FPR 맞춤 | TPR 원본 | TPR 맞춤 |
|---|---|---|---|---|---|---|---|---|
| validation | 0.590 | 0.532 | 0.500 | 0.499 | 0.005 | 0.006 | 0.006 | 0.004 |
| test1_nyt_mj | 0.586 | 0.544 | 0.498 | 0.496 | 0.004 | 0.008 | 0.000 | 0.000 |
| test2_bbc_dalle | 0.817 | 0.726 | 0.614 | 0.558 | 0.012 | 0.008 | 0.240 | 0.124 |
| test3_cnn_dalle | 0.789 | 0.678 | 0.596 | 0.542 | 0.060 | 0.040 | 0.252 | 0.124 |
| test4_bbc_sdxl | 0.606 | 0.588 | 0.514 | 0.516 | 0.016 | 0.012 | 0.044 | 0.044 |
| test5_cnn_sdxl | 0.582 | 0.546 | 0.528 | 0.520 | 0.048 | 0.040 | 0.104 | 0.080 |
| **test 평균** | **0.676** | **0.616** | **0.550** | **0.526** | **0.028** | **0.022** | **0.128** | **0.074** |

거의 모든 사진을 "진짜"라고 판정해요 (TPR 0~25%). ProGAN으로 학습한 헤드라 Midjourney·SDXL 같은 확산 모델 사진은 잘 못 잡아요. AUC도 0.55~0.82로 낮아서, 임계값을 바꿔도 크게 나아지지 않아요. 참고로 validation에서 임계값을 다시 정하면 값이 0.00005까지 내려가고, 이번엔 반대로 진짜도 대부분 AI로 판정해요 (test FPR 84%, 정확도 54%).

### 재학습 헤드 (임계값 0.5864)

| split | AUC 원본 | AUC 맞춤 | 정확도 원본 | 정확도 맞춤 | FPR 원본 | FPR 맞춤 | TPR 원본 | TPR 맞춤 |
|---|---|---|---|---|---|---|---|---|
| validation | 0.999 | 0.984 | 0.992 | 0.782 | 0.006 | 0.004 | 0.990 | 0.567 |
| test1_nyt_mj | 1.000 | 0.996 | 0.996 | 0.790 | 0.004 | 0.000 | 0.996 | 0.580 |
| test2_bbc_dalle | 0.484 | 0.768 | 0.468 | 0.630 | 0.452 | 0.148 | 0.388 | 0.408 |
| test3_cnn_dalle | 0.314 | 0.714 | 0.370 | 0.648 | 0.704 | 0.224 | 0.444 | 0.520 |
| test4_bbc_sdxl | 0.879 | 0.953 | 0.752 | 0.868 | 0.464 | 0.160 | 0.968 | 0.896 |
| test5_cnn_sdxl | 0.829 | 0.945 | 0.636 | 0.854 | 0.708 | 0.204 | 0.980 | 0.912 |
| **test 평균** | **0.701** | **0.875** | **0.644** | **0.758** | **0.466** | **0.147** | **0.755** | **0.663** |

## 주의: 재학습 헤드는 JPEG 압축 품질로 판정하고 있어요

사진마다 JPEG 압축 품질을 재 봤어요 (split·정답별 80장, 양자화 표로 추정).

| | 진짜 사진 | AI 사진 |
|---|---|---|
| train · validation · test1 (NYT) | JPEG 품질 약 **61** | Midjourney JPEG 품질 **75** |
| test2·3 (DALL-E) | JPEG 품질 75~80 | **PNG** (압축 없음) |
| test4·5 (SDXL) | JPEG 품질 75~80 | JPEG 품질 **75** |

- train에서 진짜와 AI의 압축 품질이 달라서, 헤드가 "품질 75로 압축된 사진 = AI"라는 지름길을 배웠어요.
- 그래서 test1(NYT)은 AUC 1.000이 나오지만 이 점수는 부풀려진 값이에요.
- BBC·CNN 진짜 사진은 품질 75~80이라 AI로 많이 잘못 판정돼요 (원본 FPR 45~70%).
- DALL-E PNG는 압축 흔적이 없어서 진짜로 판정돼요. 그래서 test3 원본 AUC가 0.314로 찍는 것(0.5)보다도 낮아요.
- UnivFD는 가운데 224만 잘라 보기 때문에, 원본과 맞춘 사진은 거의 같은 픽셀을 봐요. 둘의 차이는 사실상 **JPEG 95로 다시 저장했는지**뿐이에요. 다시 저장하면 압축 흔적이 일부 덮여서 맞춘 사진 점수가 오른 거예요. 반대로 validation·test1에서는 맞춘 사진의 TPR이 57~58%로 떨어져요. 지름길이 일부 지워졌기 때문이에요.
- 그래서 대표 결과 파일(`ai_photos.csv`)에는 지름길 영향이 더 적은 **맞춘 사진** 결과를 넣었어요. 원본 결과는 `univfd/`에 따로 있어요.

**팀 전체에 해당하는 점**: train으로 학습하는 모든 사진 판별기가 같은 지름길을 배울 수 있어요. test1(NYT) 점수만 보면 안 되고, BBC·CNN test와 맞춘 사진 결과를 같이 봐야 해요.

## 추가 실험: 압축을 섞어 재학습 (보강 헤드)

압축 품질 지름길을 없애려고, 학습할 때만 사진을 무작위로 바꿔 봤어요. **팀 공용 데이터(받은 사진 파일)는 하나도 바꾸지 않았어요.** 메모리에서 복사본을 만들어 특징만 뽑았어요.

- **보강 학습 (train만)**: train 사진마다 복사본 3장을 만들어요. 50% 확률로 0.5~1.0배 축소, 10% 확률로 살짝 흐리게, 그리고 항상 JPEG 품질 30~95(무작위)로 다시 저장. 진짜·AI 똑같이 적용해서 압축 품질로는 구분할 수 없게 했어요. 헤드 설정은 위와 같고, 임계값은 원본 validation에서 정한 **0.4698**이에요.
- **SNS 조건 (추가 시험)**: SNS에 올라가 줄어들고 다시 압축된 상황을 흉내 냈어요. validation·test 사진 전부 똑같이 짧은 변 512px로 줄이고 JPEG 75로 저장. **팀 공식 비교에는 원본·맞춤 결과를 쓰고, SNS 조건은 참고용이에요.**

### test 평균

| 헤드 | AUC 원본 | AUC 맞춤 | AUC SNS | FPR 원본 | FPR 맞춤 | FPR SNS |
|---|---|---|---|---|---|---|
| 공개 가중치 @0.5 | 0.676 | 0.616 | 0.542 | 0.028 | 0.022 | 0.022 |
| 원본으로 재학습 @0.5864 | 0.701 | **0.875** | **0.806** | 0.466 | **0.147** | 0.603 |
| 압축 섞어 재학습 @0.4698 | 0.687 | 0.782 | 0.760 | 0.388 | 0.259 | **0.438** |

### split별 AUC

| split | 재학습 원본 | 재학습 맞춤 | 재학습 SNS | 보강 원본 | 보강 맞춤 | 보강 SNS |
|---|---|---|---|---|---|---|
| validation | 0.999 | 0.984 | 0.986 | 0.994 | 0.979 | 0.989 |
| test1_nyt_mj | 1.000 | 0.996 | 0.996 | 0.998 | 0.993 | 0.997 |
| test2_bbc_dalle | 0.484 | 0.768 | 0.679 | 0.443 | 0.599 | 0.605 |
| test3_cnn_dalle | 0.314 | 0.714 | 0.665 | 0.428 | 0.624 | 0.613 |
| test4_bbc_sdxl | 0.879 | 0.953 | 0.842 | 0.772 | 0.840 | 0.775 |
| test5_cnn_sdxl | 0.829 | 0.945 | 0.848 | 0.793 | 0.851 | 0.808 |

### 해석

- **압축 지름길은 줄었어요.** 학습과 같은 종류(NYT + Midjourney)의 AI 사진을 다시 압축했을 때 맞히는 비율(validation 맞춤 TPR)이 57% → 82%로 올랐어요.
- **하지만 다른 생성기·출처(test2~5)에서는 오히려 떨어졌어요** (맞춤 AUC 0.875 → 0.782). 압축 힌트를 지우니 Midjourney 사진 특유의 느낌이 남은 것 같아요. 정확한 원인은 확인하지 못했어요.
- **결론**: MiRAGeNews train에는 생성기가 Midjourney 하나뿐이라, 이 데이터로 헤드만 다시 가르치는 방식은 다른 생성기로 일반화하는 데 한계가 있어요.
- **SNS 조건에서 진짜 뉴스 사진 오탐이 많아요.** 재학습한 헤드 둘 다 BBC·CNN 진짜 사진의 50~77%를 AI로 판정했어요. 팩트체크에서는 진짜를 가짜로 모는 게 큰 문제라 주의해야 해요.

## 우리 데이터의 생성기 구성

| split | 뉴스 출처 | AI 사진 생성기 | 학습 때 본 적 있음? |
|---|---|---|---|
| train, validation, test1 | NYT | Midjourney | 있음 (같은 종류) |
| test2, test3 | BBC, CNN | DALL-E 3 | 없음 |
| test4, test5 | BBC, CNN | SDXL | 없음 |

test2~5는 MiRAGeNews가 일부러 "처음 보는 생성기·출처"로 만든 일반화 시험이에요. 그래서 test1 점수보다 test2~5 점수가 더 중요해요.

## 다음 후보 (SOTA, 학습 없이 그대로 평가 예정)

| 후보 | 학회 | 핵심 아이디어 | 공개 가중치 | 우리 GPU(A6000 48GB) | 비고 |
|---|---|---|---|---|---|
| [Community Forensics](https://github.com/JeongsooP/Community-Forensics) | CVPR 2025 | 생성기 수천 개로 학습 | 있음 (Hugging Face, 224·384 입력) | 충분 | 여러 생성기로 학습해서 일반화에 유리할 것으로 기대 |
| [B-Free](https://github.com/grip-unina/B-Free) | CVPR 2025 | 진짜 사진을 재생성·부분 수정해 가짜를 만들어 내용·저장 방식 편향 제거 (DINOv2 ViT) | 있음 (GRIP 서버) | 충분 | 비영리 용도만 허용. 배치 처리 미지원(한 장씩) |
| [SPAI](https://github.com/mever-team/spai) | CVPR 2025 | 주파수 스펙트럼, 원본 해상도 그대로 처리 | 있음 (Google Drive) | 추론 8GB 미만 | 2026년 연구에서 최신 생성기 성능 저하 보고 |
| [AIDE](https://github.com/shilinyan99/AIDE) | ICLR 2025 | 주파수 특징 + CLIP 의미 특징 결합 | 있음 (Google Drive) | 충분 | PyTorch 2.0.1 환경 필요 |
| [NPR](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) | CVPR 2024 | 업샘플링이 남긴 이웃 픽셀 관계 | 있음 (레포 안, ProGAN·SD v1.4 학습) | 충분 | 가볍고 빠름. 학습 데이터가 오래됨 |
| [MiRAGe-Img](https://github.com/nosna/miragenews) | EMNLP 2024 Findings | 데이터셋 논문 자체 모델 (BLIP-2 특징 + 선형·개념 병목 모델) | 있음 (레포 `checkpoints/`) | 충분 | MiRAGeNews train으로 학습해서 같은 지름길 문제 가능. 논문 기준점으로만 비교 |

가중치와 코드 공개 여부는 각 공식 레포 README로 확인했어요 (2026-11-26). Community Forensics는 아래처럼 실제로 돌려 봤고, 나머지는 아직이에요.

## Community Forensics 결과 (학습 없이 그대로, 2026-11-27)

- 모델: Hugging Face `OwensLab/commfor-model-224`, `-384` (ViT-S). 출력을 sigmoid 하면 AI일 확률이에요.
- 전처리: 공식 test 설정 그대로예요. 짧은 변을 256(384 모델은 440)으로 맞추고, 가운데를 224(384)로 잘라요. 그다음 ImageNet 평균·표준편차로 정규화해요.
- 우리 데이터로는 전혀 학습하지 않았어요. train 사진은 쓰지 않았어요.
- 임계값은 두 가지로 봤어요.
  - 0.5 그대로
  - 원본 validation에서 정한 값 하나를 모든 test에 그대로 적용 (224: 0.0193, 384: 0.0067)
- SNS 조건은 UnivFD 때와 같아요. 짧은 변 512로 줄이고 JPEG 75로 다시 저장한 사진을 메모리에서만 만들었어요.

### test 평균 AUC: UnivFD와 비교

| 방법 | 원본 | 맞춤 | SNS |
|---|---|---|---|
| UnivFD 공개 가중치 | 0.676 | 0.616 | 0.542 |
| UnivFD 재학습 헤드 | 0.701 | 0.875 | 0.806 |
| UnivFD 보강 헤드 | 0.687 | 0.782 | 0.760 |
| Community Forensics 224 | 0.948 | 0.914 | 0.931 |
| **Community Forensics 384** | **0.979** | **0.948** | **0.970** |

### split별 AUC (Community Forensics 384)

| split | 원본 | 맞춤 | SNS |
|---|---|---|---|
| validation | 0.944 | 0.840 | 0.936 |
| test1 NYT·Midjourney | 0.985 | 0.838 | 0.977 |
| test2 BBC·DALL-E 3 | 0.996 | 1.000 | 0.973 |
| test3 CNN·DALL-E 3 | 0.991 | 0.999 | 0.952 |
| test4 BBC·SDXL | 0.972 | 0.936 | 0.979 |
| test5 CNN·SDXL | 0.951 | 0.967 | 0.969 |

### 임계값별 test 평균 (Community Forensics 384)

| 임계값 | 사진 | 정확도 | FPR (진짜를 AI로 오판) | TPR (AI를 잡아냄) |
|---|---|---|---|---|
| 0.5 | 원본 | 0.832 | 0.013 | 0.676 |
| 0.5 | 맞춤 | 0.805 | 0.007 | 0.618 |
| 0.5 | SNS | 0.798 | 0.015 | 0.611 |
| validation (0.0067) | 원본 | 0.905 | 0.148 | 0.958 |
| validation (0.0067) | 맞춤 | 0.843 | 0.120 | 0.806 |
| validation (0.0067) | SNS | 0.893 | 0.155 | 0.942 |

### 해석

- **처음 보는 생성기에서도 잘 맞혀요.** DALL-E 3 test(2·3)에서 UnivFD 재학습 헤드는 AUC 0.71~0.77이었어요. Community Forensics 384는 0.99 이상이에요. 여러 생성기로 학습한 효과로 보여요.
- **SNS처럼 다시 압축해도 거의 안 떨어져요** (원본 0.979 → SNS 0.970). 압축 품질 지름길에 기대지 않는다는 근거예요. 공식 학습에 JPEG 보강이 들어 있어요 (`JPEGinMemory`).
- **0.5에서는 너무 조심스러워요.** 진짜를 AI로 잘못 보는 일은 거의 없어요 (FPR 1% 안팎). 대신 AI 사진의 1/3 정도를 놓쳐요. validation에서 정한 임계값(0.0067)을 쓰면 AI를 95% 넘게 잡아요. 대신 BBC·CNN 진짜 사진의 12~25%를 AI로 봐요. 임계값을 NYT 사진만 있는 validation에서 정했기 때문이에요.
- **맞춘 사진(256)에서 test1 점수가 떨어져요** (0.985 → 0.838). 384 모델은 256 사진을 440으로 키워서 넣어요. 그래서 생성 흔적이 흐려졌을 수 있어요. 다만 224 모델도 test1에서 떨어져서, 정확한 원인은 확인하지 않았어요.
- **지금까지 가장 좋은 모델은 Community Forensics 384예요.** 원본·맞춤·SNS 세 조건 모두에서 1등이에요.

## 교차 시험 세트

사진 판정은 글을 보지 않아서, `cross_test.csv`의 칸별 AI 판정 정확도는 위 표에서 바로 나와요. 진짜 사진 칸은 1 − FPR, AI 사진 칸은 TPR이에요. 글이 사실이든 거짓이든 같은 값이에요.

## 파일

| 파일 | 내용 |
|---|---|
| `ai_photos.csv` | 대표 결과 (재학습 헤드 + 맞춘 사진, test 2,500장) |
| `univfd/preds_<방법>_t<임계값>_<raw\|norm>.csv` | 방법·임계값·사진 종류별 test 판정 |
| `univfd/metrics_all.csv`, `univfd/thresholds.json` | 모든 지표와 임계값 |
| `univfd/extract_features.py` | CLIP 특징 추출·캐싱 |
| `univfd/evaluate.py` | 공개 가중치 평가 + 헤드 재학습·평가 |
| `univfd/extract_aug_features.py` | 보강 train·SNS 조건 사진의 특징 추출 (원본 파일은 안 바꿈) |
| `univfd/evaluate_aug.py` | 세 헤드를 원본·맞춤·SNS 조건에서 비교 |
| `univfd/preds_augmented_<raw\|norm\|sns>.csv`, `univfd/metrics_aug_compare.csv` | 보강 헤드 판정, 비교 지표 |
| `commfor/eval_commfor.py` | Community Forensics 학습 없이 평가 (원본·맞춤·SNS) |
| `commfor/metrics_commfor<224\|384>.csv`, `commfor/thresholds_commfor<224\|384>.json` | 지표와 임계값 |
| `commfor/preds_commfor<224\|384>_<fixed0.5\|tval>_<raw\|norm\|sns>.csv` | test 판정 (image_id, pred, score) |

재현 (저장소 맨 위 폴더에서, 공식 코드는 `../UniversalFakeDetect`에 클론):

```bash
pip install ftfy regex scikit-learn
python results/yumin/univfd/extract_features.py --univfd ../UniversalFakeDetect
python results/yumin/univfd/evaluate.py --univfd ../UniversalFakeDetect
python results/yumin/univfd/extract_aug_features.py --univfd ../UniversalFakeDetect
python results/yumin/univfd/evaluate_aug.py --univfd ../UniversalFakeDetect
# Community Forensics (공식 코드는 ../Community-Forensics에 클론, timm 필요)
python results/yumin/commfor/eval_commfor.py --commfor ../Community-Forensics --size 224
python results/yumin/commfor/eval_commfor.py --commfor ../Community-Forensics --size 384
```
