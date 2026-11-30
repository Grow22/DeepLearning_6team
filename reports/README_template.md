# MiRAGeNews 진위 판별 실험: UnivFD + Claude 웹 검색

장성준 · 팀원 Qwen 실험([`qwen-mirage-experiment`](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment))과 같은 데이터·지표로 평가

## 핵심 결과

- 최종 Accuracy <<final_accuracy>>, Balanced Accuracy <<final_balanced_accuracy>>, Macro F1 <<final_macro_f1>>로 팀원 Qwen A–E와 Always FALSE 기준선보다 모두 높았고, FPR(<<final_fpr>>)은 가장 낮았다.
- 차이는 주로 텍스트 판별에서 나왔다. 텍스트 Accuracy는 <<text_accuracy>>(Qwen 실험 최고 <<qwen_text_best_acc>>), 이미지 Accuracy는 <<image_accuracy>>(Qwen 실험 최고 <<qwen_image_best_acc>>)였다.
- 약점은 이미지 판별이다. 학습에 쓴 Midjourney(test1)는 <<test1_image_acc>>였지만 처음 보는 DALL-E 3(test2·3)는 <<test2_image_acc>>·<<test3_image_acc>>로 무작위 수준이었다. 최종 오탐(정상 문항을 허위로 판정)의 <<final_fp_image_share>>는 이미지를 AI로 잘못 본 문항이었다.
- 텍스트 판별에 외부 웹 검색을 썼으므로, 외부 검색 없이 Qwen 2B 모델을 쓴 팀원 실험과 조건이 같지는 않다.

## 방법

| 판별 | 방법 | 학습·기준값 |
|---|---|---|
| 이미지 | UnivFD: 고정된 CLIP ViT-L/14의 이미지 특징(768차원) + 로지스틱 회귀 | Train 정규화 이미지 <<n_train>>장(실제 NYT + Midjourney)으로 학습, 기준값 <<threshold>>(Validation에서 선정) |
| 텍스트 | Claude Haiku 5.5가 웹 검색(최대 2회)으로 원 기사를 찾아 대조 | 학습 없음, 거짓일 확률 0.5 이상이면 FALSE |
| 최종 | 텍스트가 FALSE이거나 이미지가 FAKE이면 FALSE (AND 규칙) | — |

평가는 팀원과 같은 통합 Test 5,000문항(정규화 이미지)에서 FALSE·FAKE를 Positive로 계산했다. 텍스트 판별은 $34.42(약 41분), 이미지 판별은 CPU 2코어에서 약 45분(무료) 걸렸다.

## 결과

### 최종 판별

<<table_final>>

Qwen A–E의 구성은 [팀원 보고서](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment)를 따른다.

### 판별기별

<<table_detectors>>

### 테스트 분할별 정확도

![테스트 분할별 이미지·텍스트·최종 정확도](reports/figures/split_accuracy.png)

## 한계

- MiRAGeNews의 실제 텍스트는 실제 뉴스 캡션이라 웹 검색으로 원문을 찾을 수 있다. 원문이 인터넷에 없는 허위 정보에는 약할 수 있고, 검색 결과가 시점에 따라 달라 재현성이 완전하지 않다.
- 텍스트 기준값은 비용(약 $50) 때문에 Validation에서 고르지 않고 0.5로 고정했다.

## 재현

저장소 맨 위 폴더에서 실행한다.

```bash
pip install onnxruntime huggingface_hub tokenizers scikit-learn pillow numpy pyarrow matplotlib anthropic
pip install openvino                                   # 선택: 인텔 CPU에서 몇 배 빨라짐
python data_preparation/prepare_all.py                 # 데이터 (정규화 이미지 포함)
python results/장성준/univfd_normalized.py              # 이미지 판별 (CPU 2코어 약 45분)
python results/장성준/factcheck.py                      # 텍스트 판별 (약 $35, ANTHROPIC_API_KEY 필요)
mkdir -p data/qwen && git fetch origin qwen-mirage-experiment
git show FETCH_HEAD:final_predictions.csv > data/qwen/final_predictions.csv   # 팀원 예측 (비교용)
python reports/build_report.py --qwen data/qwen/final_predictions.csv      # 표·그림·README
```

텍스트 판별 결과(`results/장성준/factcheck_scores.csv`)는 저장소에 있어 다시 판정하지 않아도 된다. 문항별 예측과 지표는 `reports/data/`에 있다.
