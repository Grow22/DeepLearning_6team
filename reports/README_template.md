# MiRAGeNews 기반 멀티모달 뉴스 진위 판별 실험

**UnivFD 방식 이미지 판별과 Claude 웹 검색 사실 확인을 결합한 방식**

실험 보고서 · 장성준 · CPU 2코어 클라우드 환경 · 정규화 이미지 평가 · 팀원 Qwen 실험(`qwen-mirage-experiment`)과 같은 평가 기준

## 초록 (Abstract)

본 실험에서는 뉴스 문항의 텍스트와 이미지 진위를 각각 판별한 뒤 두 결과를 AND 규칙으로 통합하였다. 이미지는 UnivFD 방식으로, 고정된 CLIP ViT-L/14 이미지 특징 위에 로지스틱 회귀만 학습해 실제 이미지와 AI 생성 이미지를 구분하였다. 텍스트는 Claude Haiku 5.5가 웹 검색으로 원 기사를 찾아 세부 사실을 대조하는 방식으로 판별하였다. 평가는 팀원 Qwen 실험과 같은 MiRAGeNews 통합 Test 5,000문항과 같은 지표로 수행하였다.

실험 결과 최종 Accuracy는 <<final_accuracy>>, Balanced Accuracy는 <<final_balanced_accuracy>>, Macro F1은 <<final_macro_f1>>였다. 모든 문항을 FALSE로 분류하는 기준선(Accuracy <<always_false_accuracy>>, Balanced Accuracy <<always_false_balanced_accuracy>>)보다 높았고, 정상 콘텐츠 오탐률(FPR)은 <<final_fpr>>였다. 개별 판별기의 Accuracy는 텍스트 <<text_accuracy>>, 이미지 <<image_accuracy>>였다. 이미지 판별은 학습에 사용한 Midjourney 분할(test1)에서 <<test1_image_acc>>였으나 처음 보는 생성 모델에서는 크게 낮았고, 이것이 최종 오탐의 주된 원인이었다. 같은 문항에서 팀원 Qwen 실험의 다섯 모델과 비교하면 Accuracy, Balanced Accuracy, Macro F1이 모두 가장 높고 FPR은 가장 낮았다. 다만 본 방식은 텍스트 판별에 외부 웹 검색을 사용한다는 조건 차이가 있다.

**주요어:** MiRAGeNews, UnivFD, CLIP, 로지스틱 회귀, Claude, 웹 검색 사실 확인, 멀티모달 진위 판별

---

## 1. 서론

### 1.1 연구 목적

팀은 같은 데이터와 같은 평가 기준에서 팀원마다 다른 판별 방식을 시험하고 비교하기로 하였다. 본 실험은 그중 하나로, 이미지에는 사전 학습된 시각-언어 모델의 특징을 그대로 쓰는 UnivFD 방식을, 텍스트에는 외부 웹 검색으로 사실을 확인하는 대규모 언어 모델을 적용하였다. 두 판별기의 개별 성능과 통합 성능을 측정하고, 같은 문항에서 팀원 Qwen 실험과 비교한다.

### 1.2 연구 질문

| 구분 | 연구 질문 | 주요 비교 |
|---|---|---|
| RQ1 | UnivFD 방식은 정규화 이미지에서 실제/AI 이미지를 얼마나 구분하는가? | 이미지 개별 성능, 생성 모델별 성능 |
| RQ2 | 웹 검색 기반 사실 확인은 텍스트 진위 판별에 얼마나 효과적인가? | 텍스트 개별 성능, 판정 분포 |
| RQ3 | 두 판별기를 AND 규칙으로 통합했을 때 최종 성능은 어떠한가? | 최종 성능, Always FALSE 기준선, 조합별·분할별 성능 |
| RQ4 | 같은 문항에서 팀원 Qwen 실험과 비교하면 어떤 차이가 있는가? | Qwen A–E와의 지표 비교 |

### 1.3 연구 범위 및 과업 정의

본 실험은 데이터셋의 정답 라벨을 기준으로 한 이진 분류 실험이다. 텍스트 TRUE/FALSE는 원본·변형 문장에 부여된 데이터셋 라벨이고, 이미지 REAL/FAKE는 실제 이미지와 AI 생성 이미지의 라벨이다. 팀원 실험과 같이 텍스트와 이미지의 의미적 일치 여부는 별도로 판별하지 않는다. 카드뉴스(텍스트를 이미지 위에 합성한 형태)는 팀 결정에 따라 본 보고서의 범위에서 제외하였다. 카드뉴스 실험 결과는 main 브랜치의 `results/장성준/README.md`에 있다.

---

## 2. 데이터셋 및 실험 환경

### 2.1 데이터셋과 전처리

[MiRAGeNews 데이터셋](https://huggingface.co/datasets/anson-huang/mirage-news)을 팀 저장소의 데이터 준비 코드(`data_preparation/prepare_all.py`)로 받았다. 이미지는 팀원 실험과 같이 가운데 256×256을 잘라 같은 품질의 JPEG로 저장한 정규화 이미지를 사용하였다. 실제 이미지와 AI 이미지의 크기·형식 차이가 판별 근거가 되지 않도록 하기 위함이다.

| 데이터 | Train | Validation | Test |
|---|---:|---:|---:|
| 정규화 이미지 | <<n_train>> | <<n_val>> | <<n_test_images>> |
| 텍스트 | 사용하지 않음 | 사용하지 않음 | 통합 Test에 포함 (고유 1,660개) |
| 통합 텍스트·이미지 문항 | — | — | 5,000 |

*표 1. 데이터 분할. 이미지 수는 정규화 이미지가 있는 표본 기준으로 팀원 실험과 같다. 텍스트 판별기는 학습하지 않으므로 Train·Validation 텍스트를 쓰지 않았다.*

### 2.2 통합 테스트 구성 및 정답 정의

팀원 실험과 같이 텍스트가 TRUE이고 이미지가 REAL인 경우에만 최종 TRUE로 정의한다. 나머지 세 조합은 모두 최종 FALSE이다.

| 텍스트 정답 | 이미지 정답 | 최종 정답 | 문항 수 |
|---|---:|---:|---:|
| TRUE | REAL | TRUE | 1,250 |
| TRUE | FAKE | FALSE | 1,250 |
| FALSE | REAL | FALSE | 1,250 |
| FALSE | FAKE | FALSE | 1,250 |
| 합계 | — | — | 5,000 |

*표 2. 통합 테스트의 네 가지 진위 조합. 최종 라벨은 TRUE 25%, FALSE 75%로 불균형하다.*

통합 Test는 데이터 준비 코드가 만든 교차 시험 세트(`cross_test.csv`)이며, 문항 번호(`item_id`)가 팀원 실험과 같다. 5,000문항은 고유 이미지 2,500장과 고유 텍스트 1,660개로 구성되며, 같은 이미지·텍스트가 여러 문항에 반복되므로 5,000개를 독립 관측으로 보지 않는다.

### 2.3 테스트 분할

| 분할 ID | 뉴스 출처 / 생성 모델 | 문항 수 |
|---|---|---:|
| test1_nyt_mj | NYT / Midjourney | 1,000 |
| test2_bbc_dalle | BBC / DALL-E 3 | 1,000 |
| test3_cnn_dalle | CNN / DALL-E 3 | 1,000 |
| test4_bbc_sdxl | BBC / SDXL | 1,000 |
| test5_cnn_sdxl | CNN / SDXL | 1,000 |

*표 3. 다섯 가지 테스트 분할. 이미지 판별기는 Train의 Midjourney 이미지로만 학습했으므로 test1은 학습 때 본 생성 모델, test2–5는 처음 보는 생성 모델이다.*

### 2.4 구현 환경

| 구분 | 설정 |
|---|---|
| 실행 환경 | 클라우드 작업 환경, CPU 2코어 (GPU 없음) |
| 이미지 특징 | CLIP ViT-L/14 이미지 인코더 (`Xenova/clip-vit-large-patch14`, ONNX, 768차원), OpenVINO bfloat16 |
| 이미지 분류기 | scikit-learn 로지스틱 회귀 (L2 정규화 → 표준화 → 로지스틱 회귀) |
| 텍스트 판별 | `claude-haiku-5-5`, 웹 검색 도구 (`web_search_20250305`, 텍스트당 최대 2회) |
| 외부 웹 검색 | 텍스트 판별에서 사용 |
| 모델 추가 학습 | CLIP은 고정, 로지스틱 회귀만 학습 |

*표 4. 구현 환경.*

---

## 3. 시스템 설계 및 실험 방법

### 3.1 전체 판별 구조

각 문항의 텍스트와 이미지를 따로 판별한 뒤 두 결과를 AND 규칙으로 통합한다.

```mermaid
flowchart TD
    A[뉴스 문항] --> T[텍스트]
    A --> I[이미지: 정규화 256x256]
    T --> TC[Claude Haiku 5.5 + 웹 검색]
    TC --> TP[거짓일 확률 0.5 이상이면 FALSE]
    I --> IC[CLIP ViT-L/14 이미지 특징 768차원]
    IC --> IL[로지스틱 회귀]
    IL --> IP[AI일 확률이 기준값 이상이면 FAKE]
    TP --> F[AND 규칙]
    IP --> F
    F --> O[최종 TRUE 또는 FALSE]
```

### 3.2 이미지 판별: UnivFD 방식

UnivFD(Ojha 외, CVPR 2023)는 실제/가짜 구분용으로 학습되지 않은 대규모 사전 학습 모델의 특징 공간에서 선형 분류기만 학습하는 방식이다. 본 실험에서는 CLIP ViT-L/14 이미지 인코더를 고정한 채 이미지마다 768차원 특징을 추출하고, L2 정규화와 표준화를 거쳐 로지스틱 회귀를 학습하였다. 원 논문은 ProGAN 이미지로 학습했으나, 본 실험은 MiRAGeNews Train의 정규화 이미지(실제 NYT 이미지와 Midjourney 생성 이미지)로 다시 학습하였다.

### 3.3 텍스트 판별: Claude Haiku 5.5 + 웹 검색

텍스트마다 Claude Haiku 5.5가 웹 검색(최대 2회)으로 원 기사를 찾고, 인물·행위·장소·시점·수치를 대조해 TRUE, FALSE, INSUFFICIENT(근거 부족) 중 하나와 거짓일 확률을 출력한다. 문체가 AI가 쓴 것처럼 보이는지는 근거로 쓰지 않도록 지시하였다. 거짓일 확률이 0.5 이상이면 FALSE로 판정하며, INSUFFICIENT도 거짓일 확률로 나눈다. 고유 텍스트 1,660개를 한 번씩 판정해 5,000문항에 연결하였다. 비용은 $34.42(웹 검색 3,003회), 소요 시간은 약 41분이었다.

팀원 실험과 달리 외부 웹 검색을 사용한다. MiRAGeNews의 실제 텍스트는 실제 뉴스 캡션이므로 검색으로 원문을 찾을 수 있다는 점이 이 방식의 장점이자, 다른 방식과 비교할 때 고려해야 할 조건이다.

### 3.4 최종 통합 규칙

```text
if text_prediction == FALSE or image_prediction == FAKE:
    final_prediction = FALSE
else:
    final_prediction = TRUE
```

두 판별기 모두 항상 TRUE/FALSE(REAL/FAKE) 중 하나를 출력하므로 UNKNOWN은 생기지 않는다.

---

## 4. Validation과 기준값 선정

이미지 분류기의 규제 강도 C는 Validation AUC로, 판정 기준값은 Validation Accuracy로 골랐다. Validation은 실제·AI 이미지 수가 같으므로 Accuracy와 Balanced Accuracy가 같다. 정확도가 같은 기준값이 여럿이면 0.5에 가장 가까운 값을 택하였다.

| 파라미터 | 탐색 범위 | 선정값 |
|---|---|---:|
| C | 0.001, 0.01, 0.1, 1 | <<c_value>> (Validation AUC <<val_auc>>) |
| 이미지 기준값 | 0.01–0.99 (간격 0.01) | <<threshold>> (Validation Accuracy <<val_acc_t>>, 0.5일 때 <<val_acc_05>>) |
| 텍스트 기준값 | — | 0.5 고정 |

*표 5. Validation 설정. 텍스트 기준값은 Validation 2,500개를 판정하는 데 약 $50가 들어 고르지 않고 0.5로 고정하였다.*

---

## 5. 평가 방법

팀원 실험과 같이 텍스트 및 최종 판정에서는 FALSE를, 이미지 판정에서는 FAKE를 Positive로 정의한다. Recall은 허위 콘텐츠 탐지율이고 FPR은 실제 정상 콘텐츠를 허위로 분류한 비율이다.

| 지표 | 계산식 및 해석 |
|---|---|
| Accuracy | (TP + TN) / N : 전체 정답 비율 |
| Precision | TP / (TP + FP) : 허위 판정 중 실제 허위 비율 |
| Recall | TP / (TP + FN) : 실제 허위 중 탐지한 비율 |
| F1 | 2TP / (2TP + FP + FN) : 허위 클래스 F1 |
| Macro F1 | (F1 허위 + F1 정상) / 2 |
| Specificity | TN / (TN + FP) : 정상 콘텐츠 정분류율 |
| Balanced Accuracy | (Recall + Specificity) / 2 |
| FPR | FP / (FP + TN) : 정상 콘텐츠 오탐률 |
| FNR | FN / (FN + TP) : 허위 콘텐츠 미탐률 |

*표 6. 평가 지표. 분모가 0이면 0으로 처리한다. 계산 코드는 팀원 보고서의 표를 팀원 예측 파일에서 그대로 재현하는지 확인하였다.*

최종 라벨의 75%가 FALSE이므로 Accuracy와 함께 Balanced Accuracy, Macro F1, FPR을 중요하게 해석한다.

---

## 6. 실험 결과

### 6.1 이미지 판별 성능 (RQ1)

<<table_image>>

*표 7. 이미지 개별 판별 성능. 통합 Test 5,000문항 기준. AUC는 <<img_auc>>이다.*

이미지 판별 Accuracy는 <<image_accuracy>>로, AI 생성 이미지의 <<image_recall>>를 탐지했으나 실제 이미지의 <<image_fpr>>를 AI 생성으로 판정하였다. 분할별로 보면 학습에 사용한 Midjourney 분할(test1)은 <<test1_image_acc>>로 거의 완벽했지만, 처음 보는 DALL-E 3 분할은 <<test2_image_acc>>(test2), <<test3_image_acc>>(test3)로 무작위 수준이었다. SDXL 분할은 AI 이미지의 <<test4_image_recall>>(test4), <<test5_image_recall>>(test5)를 탐지했지만, 실제 이미지는 <<test4_image_specificity>>, <<test5_image_specificity>>만 실제로 판정해 절반 이상을 AI로 오분류하였다. 즉 학습하지 않은 생성 모델과 다른 출처의 실제 이미지로의 일반화가 이미지 판별의 가장 큰 약점이다.

### 6.2 텍스트 판별 성능 (RQ2)

<<table_text>>

*표 8. 텍스트 개별 판별 성능. 통합 Test 5,000문항 기준. 거짓일 확률의 AUC는 <<text_auc>>이다. 고유 텍스트 1,660개 기준 Accuracy는 <<text_unique_acc>>이다.*

<<table_verdicts>>

*표 9. 텍스트 판정 분포 (문항 기준). INSUFFICIENT 비율은 <<insufficient_rate>>이다.*

텍스트 판별 Accuracy는 <<text_accuracy>>, Macro F1은 <<text_macro_f1>>였다. 실제 텍스트를 거짓으로 판정한 비율(FPR)은 <<text_fpr>>로 낮았고, 거짓 텍스트의 <<text_recall>>를 탐지하였다. 문항의 <<insufficient_rate>>는 INSUFFICIENT 판정이었는데, 날짜 없이 '월요일'처럼 시점을 쓴 캡션 등은 검색으로 원 기사를 특정하기 어려웠던 것으로 보인다. 이 경우에도 거짓일 확률로 TRUE/FALSE를 나누었으며, 놓친 거짓 텍스트의 <<text_missed_insufficient_share>>가 INSUFFICIENT 판정에서 나왔다. 즉 거짓을 사실로 확신한 경우보다, 근거를 찾지 못해 사실 쪽으로 판정한 경우가 더 많았다.

![그림 01. 텍스트·이미지 판별기 성능](reports/figures/01_detector_performance.png)

*그림 01. 텍스트·이미지 판별기 성능. Qwen 계열은 팀원 예측으로 같은 지표를 다시 계산한 값이다 (7.2절).*

### 6.3 통합 판별 성능 (RQ3)

<<table_final>>

*표 10. 최종 판별 성능과 다수 클래스 기준선.*

![그림 02. 최종 판별 성능](reports/figures/02_final_performance.png)

*그림 02. 최종 판별 성능. Qwen A·D·E는 7.2절에서 비교한다.*

최종 Accuracy는 <<final_accuracy>>로 Always FALSE 기준선(<<always_false_accuracy>>)보다 높았고, Balanced Accuracy(<<final_balanced_accuracy>>)와 Macro F1(<<final_macro_f1>>)도 기준선(<<always_false_balanced_accuracy>>, <<always_false_macro_f1>>)보다 높았다. 허위 문항의 <<final_recall>>를 탐지했으며, 정상 문항의 <<final_fpr>>를 허위로 판정하였다.

### 6.4 Confusion Matrix

<<table_confusion>>

*표 11. 혼동행렬 원소, 정상 정분류율, 허위 미탐률.*

![그림 03. 혼동행렬](reports/figures/03_confusion_matrices.png)

*그림 03. 이미지·텍스트·최종 판정의 혼동행렬 — 행은 실제, 열은 예측.*

최종 오탐(FP) <<final_fp>>건 중 <<final_fp_image_share>>는 이미지를 FAKE로 판정한 문항이었고, 텍스트를 FALSE로 판정한 문항은 <<final_fp_text_share>>였다(둘 다 해당하는 문항 포함). 텍스트 판별의 FPR은 <<text_fpr>>로 낮지만 이미지 판별의 FPR이 <<image_fpr>>이고, AND 규칙에서는 둘 중 하나만 허위로 판정해도 최종 FALSE가 되기 때문이다.

### 6.5 진위 조합별 정확도

<<table_cases>>

*표 12. 네 가지 정답 조합별 최종 Accuracy.*

![그림 04. 정답 조합별 최종 정확도](reports/figures/04_case_accuracy.png)

*그림 04. 정답 조합별 최종 정확도.*

텍스트와 이미지가 모두 정상인 조합의 정확도가 <<case_true_real>>로 가장 낮았다. 이 조합을 맞히려면 두 판별기가 모두 정상으로 판정해야 하므로 각 판별기의 오탐이 누적된다. 반대로 둘 다 허위인 조합은 어느 한쪽만 탐지해도 정답이므로 <<case_false_fake>>로 가장 높았다. 실제 텍스트에 AI 이미지가 붙은 조합(<<case_true_fake>>)은 주로 이미지 판별에 의존하므로, 이미지 판별기의 일반화 성능이 그대로 드러난다.

### 6.6 테스트 분할별 성능

<<table_splits>>

*표 13. 테스트 분할별 성능 (분할마다 1,000문항).*

![그림 05. 테스트 분할별 정확도](reports/figures/05_split_accuracy.png)

*그림 05. 테스트 분할별 이미지·텍스트·최종 정확도.*

학습에 사용한 생성 모델의 분할인 test1에서 최종 Accuracy <<test1_final_acc>>, Balanced Accuracy <<test1_final_balanced>>, FPR <<test1_final_fpr>>로 가장 좋았다. DALL-E 3 분할은 이미지 판별이 무작위 수준이어서 최종 Balanced Accuracy가 <<test2_final_balanced>>(test2), <<test3_final_balanced>>(test3)에 머물렀다. 텍스트 판별은 분할과 관계없이 <<text_split_min>>–<<text_split_max>>로 안정적이었다.

---

## 7. 추가 분석

### 7.1 원본 이미지와 정규화 이미지

같은 방식을 원본 이미지(크기·형식을 맞추지 않은 이미지)로 학습·평가한 결과와 비교하였다.

<<table_image_ref>>

*표 14. 입력 이미지에 따른 이미지 판별 성능. 원본은 Train 10,000장으로 학습하고 기준값 0.5를 썼다.*

![그림 06. 원본 이미지와 정규화 이미지](reports/figures/06_image_original_vs_normalized.png)

*그림 06. 분할별 이미지 판별 정확도 — 원본 이미지와 정규화 이미지.*

정규화 이미지의 Accuracy는 원본보다 <<norm_drop>>p 낮았고(<<image_original_accuracy>> → <<image_accuracy>>), AUC도 <<img_auc_orig>>에서 <<img_auc>>로 낮아졌다. 분할별로는 BBC 분할의 하락이 가장 컸다(test2 <<test2_image_acc_orig>> → <<test2_image_acc>>, test4 <<test4_image_acc_orig>> → <<test4_image_acc>>). 원본 이미지의 크기·형식 차이가 판별에 일부 영향을 주었을 수 있으나, 두 조건은 학습 이미지 수(10,000장 대 <<n_train>>장)와 기준값(0.5 대 <<threshold>>)도 달라 본 실험만으로 원인을 분리할 수는 없다. 팀원 실험과 같은 조건에서 비교하기 위해 본문 결과는 정규화 이미지 기준으로 제시하였다.

### 7.2 같은 문항에서 팀원 Qwen 실험과 비교 (RQ4)

팀원 `qwen-mirage-experiment` 브랜치의 문항별 예측(`final_predictions.csv`)으로 같은 지표를 다시 계산하였다. 문항 번호가 같으므로 같은 5,000문항에서의 비교이다.

<<table_qwen_final>>

*표 15. 최종 판별 성능 비교. Qwen A–E의 구성은 팀원 보고서를 따른다 (A: Qwen + Qwen, D: Text RAG + Image RAG·GenD, E: Selective Text RAG + Image RAG·GenD).*

<<table_qwen_detectors>>

*표 16. 개별 판별기 비교. 최종 판별 성능 비교는 그림 02, 판별기 비교는 그림 01에도 있다.*


같은 5,000문항에서 본 방식의 최종 Accuracy(<<final_accuracy>>), Balanced Accuracy(<<final_balanced_accuracy>>), Macro F1(<<final_macro_f1>>)은 팀원 Qwen 실험의 다섯 모델보다 모두 높았고, FPR(<<final_fpr>>)은 가장 낮았다. Qwen 실험에서 Balanced Accuracy가 가장 높은 모델 A(<<qwen_a_balanced_accuracy>>)보다 <<balanced_gap_vs_qwen_a>>p 높다. 허위 탐지율(Recall)은 모델 D(<<qwen_d_recall>>)가 본 방식(<<final_recall>>)보다 높지만, D는 정상 문항의 <<qwen_d_fpr>>를 허위로 판정하였다.

차이의 대부분은 텍스트 판별에서 나왔다(텍스트 Accuracy <<text_accuracy>> 대 Qwen <<qwen_text_acc>>). 이미지 판별은 Image RAG + GenD(<<qwen_image_acc>>)보다 <<image_gap_vs_hybrid>>p 높은 수준이다. 단, 본 방식은 텍스트 판별에 외부 웹 검색과 상용 API 언어 모델을 사용하고, Qwen 실험은 외부 검색 없이 Colab에서 2B 모델을 사용했으므로 같은 자원 조건의 비교는 아니다.

---

## 8. 논의

**텍스트 판별.** 웹 검색으로 원 기사를 찾아 대조하는 방식은 데이터셋 라벨이 붙은 유사 문장을 참고하는 방식보다 훨씬 효과적이었다. MiRAGeNews의 거짓 텍스트는 실제 기사 캡션의 인물·장소·수치 등을 바꾼 것이므로, 원 기사를 찾으면 바뀐 부분을 직접 확인할 수 있다. 반면 근거를 찾지 못한 경우에는 사실 쪽으로 판정하는 경향이 있어, 거짓 텍스트 탐지율(<<text_recall>>)이 정상 텍스트 정분류율(<<text_specificity>>)보다 낮았다.

**이미지 판별.** UnivFD 방식은 학습에 사용한 생성 모델(Midjourney)에서는 <<test1_image_acc>>로 매우 정확했지만, 처음 보는 생성 모델로는 일반화되지 않았다. 원 논문은 한 종류의 생성 모델로 학습해도 다른 생성 모델을 탐지하는 것을 목표로 했으나, 본 실험의 뉴스 이미지 설정에서는 DALL-E 3에서 무작위 수준이었다. SDXL 분할에서는 출처가 다른 실제 이미지(BBC·CNN)를 AI로 판정하는 경우가 많았다.

**통합 규칙.** AND 규칙에서는 정상 문항을 맞히려면 두 판별기가 모두 정상으로 판정해야 한다. 텍스트 판별이 정확해도 이미지 판별의 오탐이 그대로 최종 오탐이 되어, 최종 오탐의 <<final_fp_image_share>>가 이미지 판정에서 비롯되었다. 따라서 최종 성능을 높이려면 이미지 판별기의 일반화(여러 생성 모델로 학습, 처음 보는 생성 모델에서의 기준값 조정 등)가 가장 중요하다.

**지표 해석.** 팀원 보고서가 지적한 것처럼 최종 라벨의 75%가 FALSE이므로 Accuracy만으로는 판단하기 어렵다. 본 방식은 Accuracy뿐 아니라 Balanced Accuracy와 Macro F1도 기준선과 Qwen 모델들보다 높고 FPR은 낮으므로, 허위 판정을 늘려서 얻은 Accuracy가 아니다.

## 9. 한계

- **외부 웹 검색의 이점.** MiRAGeNews의 실제 텍스트는 실제 뉴스 캡션이므로 검색으로 원문을 찾을 수 있다. 원문이 인터넷에 없는 허위 정보에서는 성능이 낮을 수 있으며, 검색 결과는 시점에 따라 달라져 재현성이 완전하지 않다.
- **텍스트 기준값.** 비용 때문에 Validation에서 고르지 않고 0.5로 고정하였다. 같은 텍스트도 다시 판정하면 결과가 약간 달라질 수 있다.
- **이미지 학습 데이터.** Train에는 Midjourney 생성 이미지만 있으므로, 다른 생성 모델에 대한 결과는 일반화 성능을 엄격하게 측정한 것이다. 여러 생성 모델로 학습하면 결과가 달라질 수 있다.
- **독립성.** 5,000문항은 이미지 2,500장과 텍스트 1,660개가 반복된 것이므로 독립 표본이 아니며, 신뢰구간과 유의성 검정은 제시하지 않았다.
- **과업 범위.** 팀 기준에 따라 텍스트와 이미지의 의미적 일치 여부와 카드뉴스 형태는 다루지 않았다.

## 10. 결론

본 실험은 UnivFD 방식 이미지 판별과 Claude 웹 검색 사실 확인을 AND 규칙으로 결합해, 팀 공통 기준인 통합 Test 5,000문항에서 최종 Accuracy <<final_accuracy>>, Balanced Accuracy <<final_balanced_accuracy>>, Macro F1 <<final_macro_f1>>를 얻었다. 텍스트 판별(<<text_accuracy>>)은 분할과 관계없이 높았고, 이미지 판별(<<image_accuracy>>)은 학습한 생성 모델에서는 정확하지만 처음 보는 생성 모델로 일반화되지 않아 최종 오탐의 주된 원인이 되었다. 같은 문항에서 팀원 Qwen 실험보다 Accuracy, Balanced Accuracy, Macro F1, FPR이 모두 좋았으나, 외부 웹 검색이라는 조건 차이를 함께 고려해야 한다. 최종 성능을 높이는 가장 직접적인 방법은 이미지 판별기의 일반화를 개선하는 것이다.

---

## 부록 A. 재현 방법

저장소 맨 위 폴더에서 차례로 실행한다. 결과는 `data/`(깃에 올리지 않음)와 `reports/`에 생긴다.

```bash
pip install onnxruntime huggingface_hub tokenizers scikit-learn pillow numpy pyarrow matplotlib anthropic
pip install openvino                                   # 선택: 인텔 CPU에서 몇 배 빨라짐

python data_preparation/prepare_all.py                 # 데이터 받기 (정규화 이미지 포함)
python results/장성준/univfd_normalized.py              # 이미지 판별 (CPU 2코어로 약 45분, 무료)
python results/장성준/factcheck.py                      # 텍스트 판별 (약 $35, 40분, ANTHROPIC_API_KEY 필요)
mkdir -p data/qwen && git fetch origin qwen-mirage-experiment                    # 팀원 예측 (비교용, 선택)
git show FETCH_HEAD:final_predictions.csv > data/qwen/final_predictions.csv
python reports/build_report.py --qwen data/qwen/final_predictions.csv      # 표·그림·README 만들기
```

텍스트 판별 결과는 `results/장성준/factcheck_scores.csv`로 저장소에 있으므로, 다시 판정하지 않고도 보고서를 만들 수 있다.

## 부록 B. 파일 구성

| 파일 | 내용 |
|---|---|
| `README.md` | 본 보고서 (`reports/build_report.py`가 `reports/README_template.md`에 숫자를 채워 만든다) |
| `reports/data/predictions.csv` | 문항별 정답·예측·점수 (텍스트·이미지 원문 없음) |
| `reports/data/metrics.csv` | 판별기별 지표와 혼동행렬 원소 (Qwen A–E 포함) |
| `reports/data/split_metrics.csv` | 분할별 정확도, 최종 Balanced Accuracy·FPR |
| `reports/data/case_accuracy.csv` | 정답 조합별 최종 정확도 |
| `reports/figures/*.png` | 그림 01–06 |
| `results/장성준/univfd_normalized.py` | 정규화 이미지 UnivFD 학습·평가 |
| `results/장성준/factcheck.py`, `factcheck_scores.csv` | 텍스트 판별 코드와 결과 |
