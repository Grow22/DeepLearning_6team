# MiRAGeNews 진위 판별 실험: 사진 CommFor + 글 Claude 웹 검색 + 맥락 CLIP

장성준 · 팀 실험 계획 PDF의 공통 아키텍처(사진 → 글 → 맥락)로 실험하고, 팀 통일 평가 세트(시험 6,250문항)로 평가했다. 교차 시험 5,000문항에서는 팀원 Qwen 실험([`qwen-mirage-experiment`](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment))과도 비교했다.

## 한눈에 보기

**최종 모델은 Exp 5다.**

1. **사진:** CommFor 384가 사진에서 무늬가 가장 많은 256×256 조각을 보고 AI 사진인지 판정한다.
2. **글:** Claude가 웹 검색으로 원래 기사를 찾아 글과 대조한다(검색 기반 RAG).
3. **맥락:** 1·2단계를 모두 통과하면 CLIP이 사진과 글이 같은 사건인지 본다.

하나라도 걸리면 FALSE(허위), 셋 다 통과하면 TRUE다.

**팀 공통 Baseline(Qwen3-VL-2B)과 비교** (통일 평가 세트 6,250문항)

| 지표 | Qwen Baseline | Exp 5 (최종) |
|---|---:|---:|
| False F1 (팀 주 지표) | <<u_baseline_f1>> | <<u_exp5_f1>> |
| Accuracy | <<u_baseline_accuracy>> | <<u_exp5_accuracy>> |
| Balanced Accuracy | <<u_baseline_ba>> | <<u_exp5_ba>> |
| 1번 실수: 진짜 뉴스를 가짜로 봄 (FPR) | <<u_baseline_fpr>> | <<u_exp5_fpr>> |
| 2번 실수: 가짜 뉴스를 놓침 (FNR) | <<u_baseline_fnr>> | <<u_exp5_fnr>> |

**표 읽는 법**

- FALSE(허위)를 Positive로 계산했다.
- 시험 세트의 80%가 FALSE라서, 모든 문항을 FALSE라고만 해도 Accuracy <<u_af_accuracy>>, False F1 <<u_af_f1>>가 나온다. 그래서 1번·2번 실수를 함께 봐야 한다.
- Baseline은 진짜 뉴스의 <<u_baseline_fpr>>를 가짜로 본다. 거의 다 가짜라고 답해서 2번 실수는 적지만, False F1은 모든 문항을 FALSE라고 했을 때(<<u_af_f1>>)보다도 낮다.
- Exp 5는 2번 실수를 <<u_exp5_fnr>>로 낮게 유지하면서 1번 실수를 <<u_exp5_fpr>>로 줄였다. 남은 약점은 1번 실수다.

## 핵심 결과

### 실험별로 바꾼 것과 결과 (통일 평가 세트)

| 비교 | 바꾼 것 | 결과 |
|---|---|---|
| Exp 1 → 2 | 3단계 맥락(CLIP)을 넣음 | 다른 사건의 글(TT_x)을 잡는 비율 <<u_exp1_tt_x>> → <<u_exp2_tt_x>>. 대신 정상(TT) 정확도 <<u_exp1_tt>> → <<u_exp2_tt>> |
| Exp 2 → 3 | 2단계 웹 검색을 끔 | 거짓 글(TF) 정확도 <<u_exp2_tf>> → <<u_exp3_tf>>. 글 판정 비용 $34.42 → $0.52 |
| Exp 2 → 4 | 1단계 사진 모델을 UnivFD → CommFor로 | 1번 실수 <<u_exp2_fpr>> → <<u_exp4_fpr>>, Accuracy <<u_exp2_accuracy>> → <<u_exp4_accuracy>> |
| Exp 4 → 5 | 1단계 조각을 가운데 → 무늬가 가장 많은 곳으로 | 1번 실수 <<u_exp4_fpr>> → <<u_exp5_fpr>>, False F1 <<u_exp4_f1>> → <<u_exp5_f1>> (**전체 최고**) |
| Exp 5 → 6 | 1단계 조각을 1개 → 5개 평균으로 | 1번 실수 <<u_exp5_fpr>> → <<u_exp6_fpr>>, False F1 <<u_exp5_f1>> → <<u_exp6_f1>> (나빠짐) |

**맥락 모듈 (Exp 1 → 2)**

- 다른 사건의 글을 잡게 됐지만, 진짜 짝도 일부 "다른 사건"으로 걸렀다.
- 기준값을 정한 Validation은 NYT 글뿐이다. BBC·CNN은 진짜 짝의 유사도가 더 낮아서 <<ctx_tt_below_low>>~<<ctx_tt_below_high>>를 다른 사건으로 봤다(NYT <<ctx_tt_below_nyt>>).

**웹 검색 (Exp 2 → 3)**

- 같은 Claude에서 검색만 끄면, Claude가 이미 아는 것만으로 판정한다(일반 LLM). 그러면 거짓 글 정확도와 Accuracy가 떨어졌다.
- 검색으로 근거를 찾는 단계(RAG)가 실제로 거짓 글을 더 잡는다는 근거다.

**사진 모델 (Exp 2 → 4)**

- CommFor로 바꾸니 1번 실수가 줄었고, Accuracy <<u_exp4_accuracy>>·Balanced Accuracy <<u_exp4_ba>>로 Exp 1–4 중 가장 높았다.

**무늬가 가장 많은 조각 (Exp 4 → 5)**

- Exp 4는 사진 가운데 256×256만 봤다. 가운데가 바닥·하늘·벽처럼 밋밋하면 진짜 사진도 AI로 보는 경우가 많았다.
- 그래서 사진 가운데 60% 안에서 무늬가 가장 많은 조각을 보게 했다.
- 1번 실수 <<u_exp4_fpr>> → <<u_exp5_fpr>>, Balanced Accuracy <<u_exp4_ba>> → <<u_exp5_ba>>, False F1 <<u_exp4_f1>> → <<u_exp5_f1>>, Accuracy <<u_exp4_accuracy>> → <<u_exp5_accuracy>>로 Exp 1–5 중 가장 높았다. 정상(TT) 정확도가 <<u_exp4_tt>> → <<u_exp5_tt>>로 오른 것이 컸다.
- 두 실험의 판정이 갈린 문항은 Exp 5만 맞힌 것이 <<mc45_exp5_only>>개, Exp 4만 맞힌 것이 <<mc45_exp4_only>>개였다(McNemar p = <<mc45_p>>).

**조각 여러 개 (Exp 5 → 6)**

- "사진을 더 넓게 봐야 하지 않나"를 확인하려고, 무늬가 많은 조각 5개의 점수를 평균냈다.
- 2번 실수는 조금 줄었지만(<<u_exp5_fnr>> → <<u_exp6_fnr>>), 1번 실수가 <<u_exp5_fpr>> → <<u_exp6_fpr>>로 늘었다. 그래서 Accuracy <<u_exp5_accuracy>> → <<u_exp6_accuracy>>, False F1 <<u_exp5_f1>> → <<u_exp6_f1>>, Balanced Accuracy <<u_exp5_ba>> → <<u_exp6_ba>>로 모두 떨어졌다.
- 판정이 갈린 문항은 Exp 5만 맞힌 것이 <<mc56_exp5_only>>개, Exp 6만 맞힌 것이 <<mc56_exp6_only>>개였다(McNemar p = <<mc56_p>>).
- 원인은 더해진 조각이 무늬 순서상 첫 조각보다 밋밋하다는 것이다. 큰 사진이 많은 시험 2~5의 진짜 사진에서 더해진 조각의 무늬 양은 첫 조각의 약 75%였다. 60%의 사진에서는 더해진 조각의 AI 점수가 첫 조각보다 높아 진짜 사진을 AI 쪽으로 끌어올렸다. Exp 4의 밋밋한 가운데 조각과 같은 약점이다.
- Validation 사진은 작아서 더해진 조각이 첫 조각과 거의 겹친다. 그래서 Validation에서는 이 차이가 드러나지 않았다.
- 그래서 **최종 모델은 Exp 5로 둔다.**

### 조각 수별 분석 (Exp 6 결과를 본 뒤)

Exp 6의 조각별 점수로 앞에서부터 1~5개를 평균해 다시 계산했다. 기준값은 조각 수마다 Validation에서 다시 골랐다. 조각 수를 고르는 데 쓰지 않은 분석이다.

<<table_crop_count>>

- 조각을 늘릴수록 False F1이 계속 내려갔다. 문제는 "5개"라는 숫자가 아니라 밋밋한 조각을 더하는 것 자체다.
- 1개는 Exp 5, 5개는 Exp 6과 같은 결과다.

### 교차 시험 5,000문항 (팀원 Qwen A–E와 비교, 맥락 모듈 없음)

- 최종 Accuracy <<final_accuracy>>, Balanced Accuracy <<final_balanced_accuracy>>, Macro F1 <<final_macro_f1>>로 팀원 Qwen A–E와 Always FALSE보다 모두 높았다. FPR(<<final_fpr>>)은 가장 낮았다.
- 차이는 주로 글 판별에서 나왔다. 글 Accuracy는 <<text_accuracy>>(Qwen 실험 최고 <<qwen_text_best_acc>>), 사진 Accuracy는 <<image_accuracy>>(Qwen 실험 최고 <<qwen_image_best_acc>>)였다.
- 이 비교의 사진 모델은 UnivFD다. 학습에 쓴 Midjourney(test1)는 <<test1_image_acc>>였지만, 처음 보는 DALL-E 3(test2·3)는 <<test2_image_acc>>·<<test3_image_acc>>로 무작위 수준이었다. 최종 오탐(정상 문항을 허위로 판정)의 <<final_fp_image_share>>는 사진을 AI로 잘못 본 문항이었다. 이 약점 때문에 통일 평가 세트에서는 CommFor(Exp 4)로 바꿨다.

## 방법

| 모듈 | 방법 | 학습·기준값 |
|---|---|---|
| 1 사진 | UnivFD: 고정된 CLIP ViT-L/14의 이미지 특징(768차원) + 로지스틱 회귀 | Train 정규화 이미지 <<n_train>>장(실제 NYT + Midjourney)으로 학습, 기준값 <<threshold>>(Validation에서 선정) |
| 1 사진 (Exp 4) | CommFor 384: Community Forensics 공개 가중치, 팀원 YuMin과 같은 모델·전처리 | 학습 없음, 기준값 <<cf_threshold>>(정규화 Validation <<cf_val_images>>장에서 선정, 정확도 <<cf_val_accuracy>>) |
| 1 사진 (Exp 5) | Exp 4와 같은 CommFor 384에, 가운데 대신 **무늬가 가장 많은 256×256 조각**을 넣음 (사진 가운데 60% 안에서 고르고, 줄이지 않음) | 학습 없음, 기준값 <<cft_threshold>>(같은 Validation <<cft_val_images>>장에서 같은 방법으로 선정, 정확도 <<cft_val_accuracy>>) |
| 1 사진 (Exp 6) | Exp 5와 같은 CommFor 384에, **무늬가 많은 256×256 조각 5개**를 넣고 로짓을 평균 (첫 조각은 Exp 5 조각, 나머지는 서로 넓이의 절반 넘게 겹치지 않게) | 학습 없음, 기준값 <<cfm_threshold>>(같은 Validation <<cfm_val_images>>장에서 같은 방법으로 선정, 정확도 <<cfm_val_accuracy>>) |
| 2 글 | Claude Haiku 5.5가 웹 검색(최대 2회)으로 원 기사를 찾아 대조 | 학습 없음, 거짓일 확률 0.5 이상이면 FALSE |
| 2 글 (Exp 3) | 같은 질문을 웹 검색 없이 (Claude가 아는 것만으로) | 같음 |
| 3 맥락 | CLIP ViT-L/14로 **원본 사진**과 글의 코사인 유사도를 재서 기준값보다 낮으면 안 맞음 | 학습 없음, 기준값 <<ctx_threshold>>(통일 Validation의 TT·TT_x <<ctx_val_items>>문항에서 선정, 정확도 <<ctx_val_accuracy>>) |
| 최종 | 사진이 FAKE이거나 글이 FALSE이면 FALSE. 둘 다 진짜일 때만 맥락을 보고, 안 맞으면 FALSE | — |

**사진을 자르는 이유 (모든 CommFor 실험 공통)**

- 진짜 뉴스 사진과 AI 사진은 파일 형식·크기가 다르다. 그대로 쓰면 모델이 생성 흔적 대신 형식·크기로 맞힐 수 있다.
- 그래서 사진을 줄이지 않고 256×256으로 잘라 같은 품질(95)의 JPEG로 저장한다(정규화). 줄이면 AI가 남긴 미세한 흔적도 지워진다.
- 3단계에는 원본 사진을 쓴다. 정규화 사진은 256×256만 남아 글과 맞춰 볼 내용이 잘리기 때문이다(팀원 YuMin과 같은 조건).

**Exp 4**

- CommFor 점수는 Colab GPU에서 다시 냈고 팀원 점수와 같게 나왔다.
- 팀원 기준값(0.0067)은 원본 사진 Validation에서 고른 값이라, UnivFD처럼 정규화 Validation에서 같은 방법으로 다시 골랐다.

**Exp 5: 무늬가 가장 많은 조각**

- Validation에서 Exp 4의 가운데 조각을 무늬 양으로 5등분하면, 가장 밋밋한 20%는 진짜 사진의 46.2%를, 가장 세밀한 20%는 22.4%를 AI로 판정했다.
- 그래서 사진 가운데 60%(가로·세로 양쪽 20%씩 뺌) 안에서, 흑백 사진의 라플라시안 절댓값 평균이 가장 큰 256×256 조각을 16px 간격으로 찾는다. 가장자리를 빼는 것은 BBC 로고 같은 글자를 고르지 않으려는 것이다.
- 정규화 방식은 그대로라서 형식·크기로 맞히는 지름길은 계속 막혀 있다.
- 설정(60%, 16px, 라플라시안)은 시험 점수를 보기 전에 정했다. 기준값은 Exp 4와 같은 방법으로 Validation에서만 골랐다.
- 시험 사진의 <<cft_test_moved>>에서 조각이 가운데를 벗어났다.
- 점수는 시연 프로그램과 같은 numpy 코드로 냈고, Validation 가운데 조각 20장에서 Exp 4 점수(Colab GPU)와 같게 나오는 것을 먼저 확인했다.

**Exp 6: 조각 여러 개의 평균**

- 합성 사진 판별 연구 TextureCrop(Konstantinidou et al., 2024)은 사진을 칸으로 나눠 무늬가 많은 칸 10개를 고르고 로짓을 평균냈다. 우리 사진은 대부분 작아서 5개로 정했다.
- 같은 범위(가운데 60%)에서 무늬가 많은 순서로 조각 5개를 고른다. 첫 조각은 Exp 5 조각이고, 나머지는 이미 고른 조각과 넓이의 절반 넘게 겹치지 않는 것만 고른다. 모자라면 무늬 순서로 채운다.
- 모든 사진에서 조각 수를 같게 했다. 시험 세트 2~5의 AI 사진은 전부 1024×1024이고 진짜 사진은 더 작아서, 사진 전체를 덮게 자르면 조각 수로 답을 맞히는 지름길이 생기기 때문이다.
- 조각 5개를 다 쓴 사진은 시험 <<cfm_test_full>>, Validation <<cfm_val_full>>였다. 나머지는 가운데 60% 안에 자리가 5개보다 적은 작은 사진이다.
- 설정(5개, 절반, 로짓 평균)은 시험 점수를 보기 전에 정했고, 기준값은 Validation에서만 골랐다.
- 첫 조각 점수는 Exp 5 점수를 다시 썼고, Validation 20장에서 다시 계산해 같게 나오는 것을 확인했다.

**평가와 비용**

- FALSE를 Positive로 계산했다.
- 통일 평가 세트는 TT(정상)·TT_x(다른 사건의 사실 글)·TF·FT·FF가 1,250문항씩이다. 교차 시험은 여기서 TT_x를 뺀 5,000문항이다.
- 글 판별은 웹 검색 $34.42(약 41분), 검색 없이 $0.52(약 10분), 사진 판별(UnivFD)은 CPU 2코어에서 약 45분(무료) 걸렸다.

## 결과

### 통일 평가 세트 (Exp 1–6)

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

- **글 판별:** 외부 웹 검색을 썼으므로, 외부 검색 없이 Qwen 2B 모델을 쓴 팀원 실험과 조건이 같지는 않다.
- **검색 재현성:** MiRAGeNews의 실제 글은 실제 뉴스 캡션이라 웹 검색으로 원문을 찾을 수 있다. 원문이 인터넷에 없는 허위 정보에는 약할 수 있고, 검색 결과가 시점에 따라 달라 재현성이 완전하지 않다.
- **글 기준값:** 비용(약 $50) 때문에 Validation에서 고르지 않고 0.5로 고정했다.
- **Validation과 시험의 출처 차이:** 기준값을 고른 Validation은 NYT 사진·글뿐이라 BBC·CNN이 섞인 시험에는 잘 맞지 않았다. 맥락 기준값은 BBC·CNN 정상 짝을 많이 걸렀다. CommFor 시험 사진 정확도는 정규화 Validation에서 고른 기준값으로 <<cf_test_accuracy>>(Exp 5의 무늬 조각은 <<cft_test_accuracy>>), 팀원 기준값(원본 사진 Validation에서 선정)으로 84.32%였다.
- **Exp 5의 아이디어:** Exp 4 결과를 분석하다 나왔고, 그 분석에는 시험 세트도 들어 있었다. 설정은 시험 점수를 보기 전에 정해 바꾸지 않았고 기준값도 Validation에서만 골랐지만, 시험 세트를 한 번도 안 본 상태의 실험은 아니다.
- **Exp 6의 설정:** 조각 수(5개)·겹침 규칙(넓이의 절반)·합치는 방법(로짓 평균)을 한 가지 설정으로만 시험했고, 결과를 본 뒤에는 바꾸지 않았다. 무늬 양이 일정 이상인 조각만 쓰는 등 다른 설정은 따로 시험해야 한다.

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
python results/장성준/commfor_texture.py score         # Exp 5: 무늬 조각 CommFor 점수 (CPU 1코어 약 1시간, --part 0/2·1/2로 나눠 동시에 가능)
python results/장성준/commfor_texture.py threshold     # Exp 5: 기준값을 Validation에서 고르기
python results/장성준/commfor_multicrop.py score       # Exp 6: 무늬 조각 5개 CommFor 점수 (첫 조각은 Exp 5 점수를 다시 씀, CPU 2코어 약 2시간, --part로 나눠 동시에)
python results/장성준/commfor_multicrop.py threshold   # Exp 6: 기준값을 Validation에서 고르기
python results/장성준/unified_eval.py                   # 통일 평가 세트 Exp 1–6 (맥락 모듈 포함)
mkdir -p data/qwen && git fetch origin qwen-mirage-experiment
git show FETCH_HEAD:final_predictions.csv > data/qwen/final_predictions.csv                                  # 팀원 Qwen A–E 예측 (교차 시험 비교용)
git show FETCH_HEAD:reports/qwen3-vl-fp16-baseline/predictions.csv > data/qwen/baseline_predictions.csv   # 팀 공통 Baseline 예측 (통일 평가 세트)
python reports/build_report.py --qwen data/qwen/final_predictions.csv --baseline data/qwen/baseline_predictions.csv   # 표·그림·README
```

글 판별 결과(`results/장성준/factcheck_scores.csv`, `factcheck_nosearch_scores.csv`)와 CommFor 점수는 저장소에 있어 다시 돌리지 않아도 된다. CommFor 점수는 Exp 4 `commfor384_norm_scores.csv`([Colab 노트북](results/장성준/commfor_colab.ipynb)), Exp 5 `commfor384_texture_scores.csv`(`commfor_texture.py`), Exp 6 `commfor384_multicrop_scores.csv`(`commfor_multicrop.py`)다. 문항별 예측과 지표는 `reports/data/`에 있다(통일 평가 세트는 `unified_*`).
