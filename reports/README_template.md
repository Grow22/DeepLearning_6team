# MiRAGeNews 진위 판별 실험: UnivFD + Claude 웹 검색 + CLIP 맥락

장성준 · 팀 실험 계획의 공통 아키텍처와 통일 평가 세트로 평가하고, 교차 시험 5,000문항에서 팀원 Qwen 실험([`qwen-mirage-experiment`](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment))과 비교

## 핵심 결과

**통일 평가 세트 (팀 공통, 시험 6,250문항)**

- 메인 Exp 2(UnivFD + Claude 웹 검색 + CLIP 맥락)는 Accuracy <<u_exp2_accuracy>>, False F1 <<u_exp2_f1>>로 Always FALSE(<<u_af_accuracy>>, <<u_af_f1>>)보다 조금 높았다. 이 세트는 80%가 FALSE라서 Balanced Accuracy(<<u_exp2_ba>>)와 정상 오탐률 FPR(<<u_exp2_fpr>>)도 함께 봐야 한다.
- 맥락 모듈을 넣으면(Exp 1 → 2) 다른 사건의 글(TT_x)을 잡는 비율이 <<u_exp1_tt_x>> → <<u_exp2_tt_x>>로 올랐지만, 정상(TT) 정확도는 <<u_exp1_tt>> → <<u_exp2_tt>>로 떨어졌다. 기준값을 정한 Validation은 NYT 글뿐인데, BBC·CNN은 정상 짝의 유사도가 더 낮아 <<ctx_tt_below_low>>~<<ctx_tt_below_high>>를 안 맞는다고 봤다(NYT <<ctx_tt_below_nyt>>).
- 웹 검색을 빼면(Exp 3) 거짓 글(TF) 정확도가 <<u_exp2_tf>> → <<u_exp3_tf>>로 떨어졌다. 글 판정 비용은 $34.42 → $0.52였다.
- 사진 판별만 CommFor로 바꾸면(Exp 2 → 4) 정상 오탐률(FPR)이 <<u_exp2_fpr>> → <<u_exp4_fpr>>로 줄고, Accuracy <<u_exp4_accuracy>>·Balanced Accuracy <<u_exp4_ba>>로 네 실험 중 가장 높았다.

**교차 시험 5,000문항 (팀원 Qwen A–E와 비교, 맥락 모듈 없음)**

- 최종 Accuracy <<final_accuracy>>, Balanced Accuracy <<final_balanced_accuracy>>, Macro F1 <<final_macro_f1>>로 팀원 Qwen A–E와 Always FALSE 기준선보다 모두 높았고, FPR(<<final_fpr>>)은 가장 낮았다.
- 차이는 주로 텍스트 판별에서 나왔다. 텍스트 Accuracy는 <<text_accuracy>>(Qwen 실험 최고 <<qwen_text_best_acc>>), 이미지 Accuracy는 <<image_accuracy>>(Qwen 실험 최고 <<qwen_image_best_acc>>)였다.
- 약점은 이미지 판별이다. 학습에 쓴 Midjourney(test1)는 <<test1_image_acc>>였지만 처음 보는 DALL-E 3(test2·3)는 <<test2_image_acc>>·<<test3_image_acc>>로 무작위 수준이었다. 최종 오탐(정상 문항을 허위로 판정)의 <<final_fp_image_share>>는 이미지를 AI로 잘못 본 문항이었다.

## 방법

| 모듈 | 방법 | 학습·기준값 |
|---|---|---|
| 1 사진 | UnivFD: 고정된 CLIP ViT-L/14의 이미지 특징(768차원) + 로지스틱 회귀 | Train 정규화 이미지 <<n_train>>장(실제 NYT + Midjourney)으로 학습, 기준값 <<threshold>>(Validation에서 선정) |
| 1 사진 (Exp 4) | CommFor 384: Community Forensics 공개 가중치, 팀원 YuMin과 같은 모델·전처리 | 학습 없음, 기준값 <<cf_threshold>>(정규화 Validation <<cf_val_images>>장에서 선정, 정확도 <<cf_val_accuracy>>) |
| 2 글 | Claude Haiku 5.5가 웹 검색(최대 2회)으로 원 기사를 찾아 대조 | 학습 없음, 거짓일 확률 0.5 이상이면 FALSE |
| 2 글 (Exp 3) | 같은 질문을 웹 검색 없이 (Claude가 아는 것만으로) | 같음 |
| 3 맥락 | CLIP ViT-L/14로 **원본 사진**과 글의 코사인 유사도를 재서 기준값보다 낮으면 안 맞음 | 학습 없음, 기준값 <<ctx_threshold>>(통일 Validation의 TT·TT_x <<ctx_val_items>>문항에서 선정, 정확도 <<ctx_val_accuracy>>) |
| 최종 | 사진이 FAKE이거나 글이 FALSE이면 FALSE. 둘 다 진짜일 때만 맥락을 보고, 안 맞으면 FALSE | — |

3단계에는 원본 사진을 썼다. 정규화는 1단계에서 진짜·AI 사진의 형식 차이로 맞히는 것을 막으려는 것이고, 정규화 사진은 가운데 256×256만 남아 글과 맞춰 볼 내용이 잘리기 때문이다(팀원 YuMin과 같은 조건). Exp 4의 CommFor 점수는 Colab GPU에서 다시 냈고 팀원 점수와 같게 나왔다. 팀원 기준값(0.0067)은 원본 사진 Validation에서 고른 값이라, UnivFD처럼 정규화 Validation에서 같은 방법으로 다시 골랐다.

FALSE를 Positive로 계산했다. 통일 평가 세트는 TT(정상)·TT_x(다른 사건의 사실 글)·TF·FT·FF가 1,250문항씩이고, 교차 시험은 여기서 TT_x를 뺀 5,000문항이다. 텍스트 판별은 웹 검색 $34.42(약 41분), 검색 없이 $0.52(약 10분), 이미지 판별은 CPU 2코어에서 약 45분(무료) 걸렸다.

## 결과

### 통일 평가 세트 (Exp 1–4)

<<table_unified>>

<<baseline_note>>

**종류별 정확도**

<<table_unified_types>>

### 교차 시험 5,000문항: 팀원 Qwen A–E와 비교

**최종 판별**

<<table_final>>

Qwen A–E의 구성은 [팀원 보고서](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment)를 따른다.

**판별기별**

<<table_detectors>>

**테스트 분할별 정확도**

![테스트 분할별 이미지·텍스트·최종 정확도](reports/figures/split_accuracy.png)

## 한계

- 텍스트 판별에 외부 웹 검색을 썼으므로, 외부 검색 없이 Qwen 2B 모델을 쓴 팀원 실험과 조건이 같지는 않다.
- MiRAGeNews의 실제 텍스트는 실제 뉴스 캡션이라 웹 검색으로 원문을 찾을 수 있다. 원문이 인터넷에 없는 허위 정보에는 약할 수 있고, 검색 결과가 시점에 따라 달라 재현성이 완전하지 않다.
- 텍스트 기준값은 비용(약 $50) 때문에 Validation에서 고르지 않고 0.5로 고정했다.
- 기준값을 고른 Validation은 NYT 사진·글뿐이라 BBC·CNN이 섞인 시험에는 잘 맞지 않았다. 맥락 기준값은 BBC·CNN 정상 짝을 많이 걸렀고, CommFor 시험 사진 정확도는 정규화 Validation에서 고른 기준값으로 <<cf_test_accuracy>>, 팀원 기준값(원본 사진 Validation에서 선정)으로 84.32%였다.

## 재현

저장소 맨 위 폴더에서 실행한다.

```bash
pip install onnxruntime huggingface_hub tokenizers scikit-learn pillow numpy pyarrow matplotlib anthropic
pip install openvino                                   # 선택: 인텔 CPU에서 몇 배 빨라짐
python data_preparation/prepare_all.py                 # 데이터 (정규화 이미지, 통일 평가 세트 포함)
python results/장성준/univfd_normalized.py              # 이미지 판별 (CPU 2코어 약 45분)
python results/장성준/factcheck.py --yes --export results/장성준/factcheck_scores.csv                       # 텍스트 판별 (약 $35, ANTHROPIC_API_KEY 필요)
python results/장성준/factcheck.py --no-search --yes --export results/장성준/factcheck_nosearch_scores.csv  # Exp 3 (약 $0.5)
git fetch origin image-detection/univfd-baseline       # 팀원 CommFor 시험 점수 (같게 다시 냈는지 확인용)
mkdir -p data/commfor && git show FETCH_HEAD:results/yumin/commfor/preds_commfor384_tval_norm.csv > data/commfor/preds_commfor384_tval_norm.csv
python results/장성준/commfor_norm.py threshold         # Exp 4: CommFor 기준값을 정규화 Validation에서 고르기 (점수는 Colab 노트북 결과)
python results/장성준/unified_eval.py                   # 통일 평가 세트 Exp 1–4 (맥락 모듈 포함)
mkdir -p data/qwen && git fetch origin qwen-mirage-experiment
git show FETCH_HEAD:final_predictions.csv > data/qwen/final_predictions.csv   # 팀원 예측 (비교용)
python reports/build_report.py --qwen data/qwen/final_predictions.csv      # 표·그림·README
```

텍스트 판별 결과(`results/장성준/factcheck_scores.csv`, `factcheck_nosearch_scores.csv`)와 CommFor 점수(`commfor384_norm_scores.csv`, [Colab 노트북](results/장성준/commfor_colab.ipynb)으로 냄)는 저장소에 있어 다시 돌리지 않아도 된다. 문항별 예측과 지표는 `reports/data/`에 있다(통일 평가 세트는 `unified_*`).
