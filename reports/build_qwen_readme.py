"""Build the Qwen/MiRAGeNews experiment report from the saved test predictions.
Usage: python build_qwen_readme.py --root /content/qwen_report_repo
No model inference, network access, or Git operations are performed.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

MODELS = ['A', 'B', 'C', 'D', 'E']
COLS = ['A_Baseline','B_Image_RAG_GenD','C_Text_RAG','D_Full_Hybrid','E_Selective_Hybrid']
TEXT_NAMES = ['Qwen','Text RAG','Selective Text RAG']
TEXT_COLS = ['text_prediction','text_rag_prediction','text_selective_prediction']
IMAGE_NAMES = ['Qwen','Image RAG + GenD']
IMAGE_COLS = ['baseline_image','hybrid_image']
BIN_NAMES = ['< 0.50','0.50–0.60','0.60–0.70','0.70–0.80','0.80–0.90','≥ 0.90']
FIGURES = ['01_model_performance.png','02_text_performance.png','03_image_performance.png','04_confusion_matrices.png','05_case_accuracy.png','06_split_accuracy.png','07_image_routing.png','08_text_similarity_distribution.png','09_text_similarity_accuracy.png','10_prediction_changes.png','11_false_positive_analysis.png']
SPLIT_NAMES = {'test1_nyt_mj':'NYT / Midjourney','test2_bbc_dalle':'BBC / DALL-E','test3_cnn_dalle':'CNN / DALL-E','test4_bbc_sdxl':'BBC / SDXL','test5_cnn_sdxl':'CNN / SDXL'}
EXPECTED_OVERALL = [[2911,518,732,839],[3388,317,933,362],[3383,221,1029,367],[3595,139,1111,155],[3388,319,931,362],[3750,0,1250,0]]


def cm(df, truth, prediction, positive):
    a = df[truth].eq(positive)
    b = pd.Series(True, index=df.index) if prediction == 'ALWAYS' else df[prediction].eq(positive)
    return [int((a & b).sum()), int((~a & ~b).sum()), int((~a & b).sum()), int((a & ~b).sum())]


def aggregate(df):
    required = ['item_id','split','text_truth','image_truth','final_truth','hybrid_stage','text_similarity',*COLS,*TEXT_COLS,*IMAGE_COLS]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if len(df) != 5000 or not df.item_id.is_unique or df[required].isna().any().any():
        raise ValueError('Expected 5,000 complete predictions with unique item IDs.')
    for c in ['text_truth','final_truth',*TEXT_COLS,*COLS]:
        if not set(df[c]).issubset({'TRUE','FALSE'}):
            raise ValueError(f'Unexpected labels in {c}')
    for c in ['image_truth',*IMAGE_COLS]:
        if not set(df[c]).issubset({'REAL','FAKE'}):
            raise ValueError(f'Unexpected labels in {c}')
    truth = np.where(df.text_truth.eq('TRUE') & df.image_truth.eq('REAL'),'TRUE','FALSE')
    assert np.array_equal(df.final_truth, truth), 'Ground truth AND mismatch'
    combos = [(TEXT_COLS[0],IMAGE_COLS[0]),(TEXT_COLS[0],IMAGE_COLS[1]),(TEXT_COLS[1],IMAGE_COLS[0]),(TEXT_COLS[1],IMAGE_COLS[1]),(TEXT_COLS[2],IMAGE_COLS[1])]
    for col,(t,i) in zip(COLS,combos):
        assert np.array_equal(df[col],np.where(df[t].eq('TRUE') & df[i].eq('REAL'),'TRUE','FALSE')), f'AND mismatch: {col}'
    sim = pd.to_numeric(df.text_similarity, errors='raise')
    assert np.isfinite(sim).all() and sim.between(-1.00001,1.00001).all()
    assert np.array_equal(df[TEXT_COLS[2]],np.where(sim.ge(.91),df[TEXT_COLS[1]],df[TEXT_COLS[0]])), 'Selective routing mismatch'
    assert set(df.hybrid_stage) == {'RAG','GenD'}
    out = dict(overall=[cm(df,'final_truth',c,'FALSE') for c in COLS+['ALWAYS']],text=[cm(df,'text_truth',c,'FALSE') for c in TEXT_COLS],image=[cm(df,'image_truth',c,'FAKE') for c in IMAGE_COLS],splits={},cases={},stages={},similarity=[],improvement=[],selective=int(sim.ge(.91).sum()))
    assert out['overall'] == EXPECTED_OVERALL, 'Prediction results differ from the report experiment; review narrative before reuse.'
    for s,g in df.groupby('split',sort=True):
        out['splits'][s] = {'final':[cm(g,'final_truth',c,'FALSE') for c in COLS], 'text':[cm(g,'text_truth',c,'FALSE') for c in TEXT_COLS], 'image':[cm(g,'image_truth',c,'FAKE') for c in IMAGE_COLS]}
    for t in ['TRUE','FALSE']:
        for i in ['REAL','FAKE']:
            g=df[df.text_truth.eq(t)&df.image_truth.eq(i)]
            out['cases'][f'{t}/{i}']=[len(g),*[int(g[c].eq(g.final_truth).sum()) for c in COLS]]
    for s in ['RAG','GenD']:
        g=df[df.hybrid_stage.eq(s)]
        out['stages'][s]=[len(g),int(g.hybrid_image.eq(g.image_truth).sum())]
    edges=[-np.inf,.5,.6,.7,.8,.9,np.inf]
    for lo,hi in zip(edges,edges[1:]):
        g=df[sim.ge(lo)&sim.lt(hi)]
        out['similarity'].append([len(g),*[int(g[c].eq(g.text_truth).sum()) for c in TEXT_COLS]])
    a=df[COLS[0]].eq(df.final_truth)
    for col in COLS[1:]:
        b=df[col].eq(df.final_truth)
        out['improvement'].append([int((~a&b).sum()),int((a&~b).sum()),int((a&b).sum()),int((~a&~b).sum())])
    return out


def div(a,b):
    return a/b if b else 0.0


def measures(c):
    tp,tn,fp,fn=c
    p=div(tp,tp+fp); r=div(tp,tp+fn); spec=div(tn,tn+fp)
    f1=div(2*tp,2*tp+fp+fn); f1neg=div(2*tn,2*tn+fp+fn)
    return {'Accuracy':div(tp+tn,sum(c)),'Precision':p,'Recall':r,'F1':f1,'Macro F1':(f1+f1neg)/2,'Balanced Acc.':(r+spec)/2,'Specificity':spec,'FPR':div(fp,fp+tn),'FNR':div(fn,fn+tp)}


def pct(x): return f'{x*100:.2f}%'
def num(x): return f'{x:,}'


def table(headers,rows):
    def clean(x): return str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join(['---']+['---:']*(len(headers)-1))+' |',*['| '+' | '.join(map(clean,r))+' |' for r in rows]])


def metric_table(names, matrices, keys):
    return table(['모델',*keys],[[n,*[pct(measures(c)[k]) for k in keys]] for n,c in zip(names,matrices)])


def fig(n, caption):
    return f'![그림 {n:02d}. {caption}](reports/figures/{FIGURES[n-1]})\n\n*그림 {n:02d}. {caption}.*'


def render(a):
    keys=['Accuracy','Precision','Recall','F1','Macro F1','Balanced Acc.','FPR']
    parts=[]
    def add(s): parts.append(s.strip())
    add('''# MiRAGeNews 기반 멀티모달 뉴스 진위 판별 실험

**Qwen3-VL과 검색 기반 분류 및 GenD 결합 방식의 비교 연구**

실험 보고서 초안 · Google Colab / NVIDIA Tesla T4 · 정규화 이미지 평가

## 초록 (Abstract)

본 실험에서는 멀티모달 언어 모델 Qwen3-VL-2B-Instruct를 기반으로 뉴스 텍스트와 이미지의 진위를 독립적으로 판별하고, 검색 기반 판별 방식과 사전 학습된 이미지 위변조 탐지 모델을 결합했을 때 나타나는 성능 변화를 분석하였다. MiRAGeNews의 학습 분할을 검색 인덱스로 구성하고, 검증 분할에서 검색 유사도와 라벨 일치율 및 GenD 판정 임계값을 선정하였다. 이후 네 가지 텍스트·이미지 진위 조합으로 구성된 5,000개 통합 테스트 문항에서 다섯 가지 모델 조합을 비교하였다.

실험 결과, Image RAG와 GenD를 결합한 이미지 판별 방식은 일반 Qwen 대비 Accuracy가 53.64%에서 63.76%로, Macro F1이 46.10%에서 63.52%로 증가하였다. 반면 유사 뉴스와 라벨을 제공하는 Text RAG는 텍스트 Accuracy가 64.56%에서 56.52%로 감소하였다. 두 방식을 모두 적용한 모델의 최종 Accuracy는 68.58%에서 74.68%로 증가했으나, Balanced Accuracy는 59.53%에서 53.49%로 감소하였다. 정상 콘텐츠에 대한 오탐률도 58.56%에서 88.88%로 증가하였다. 이는 허위 문항이 다수를 차지하는 평가 구성에서 Accuracy만으로 판별 성능의 개선을 판단하기 어렵다는 점을 보여준다. 따라서 향후 연구에서는 검색 근거의 적절성과 정상 콘텐츠 판별 능력을 함께 검증할 필요가 있다.

**주요어:** MiRAGeNews, Qwen3-VL, 멀티모달 진위 판별, 검색 기반 분류, RAG, GenD, 오탐률

---

## 1. 서론

### 1.1 연구 배경 및 목적

뉴스 콘텐츠의 진위 판별에는 텍스트의 사실성뿐 아니라 첨부 이미지의 생성·변형 여부에 대한 판단이 필요하다. 텍스트와 이미지 중 어느 한쪽이 허위인 경우, 다른 쪽의 정보가 정확하더라도 본 실험에서 정의한 정상 콘텐츠의 조건을 충족하지 못한다. 일반적인 멀티모달 모델은 두 유형의 입력을 처리할 수 있지만, 각 유형에 대한 판별 성능이 동일하다고 볼 수는 없다.

본 실험은 일반 Qwen의 판별 성능을 기준선으로 설정하고, 유사한 학습 사례를 검색하여 분류에 활용하는 접근이 텍스트와 이미지에서 각각 어떤 효과를 보이는지 비교한다. 또한 검색 근거가 부족한 이미지에 대해 GenD를 적용하는 조건부 판별 구조를 검토한다. 텍스트와 이미지의 개별 성능뿐 아니라 두 결과를 통합하는 과정에서 발생하는 오류의 변화를 분석하는 것이 핵심이다.

### 1.2 연구 질문

| 구분 | 연구 질문 | 주요 비교 |
|---|---|---|
| RQ1 | 검색 기반 이미지 판별과 GenD의 결합은 일반 Qwen보다 높은 이미지 판별 성능을 보이는가? | Qwen 이미지 vs. Image RAG + GenD |
| RQ2 | 라벨이 포함된 유사 뉴스 검색은 텍스트 판별에 도움이 되는가? | Qwen 텍스트 vs. Text RAG vs. 선택적 RAG |
| RQ3 | 각 판별 방식의 변화는 통합 뉴스 진위 판별에 어떤 영향을 미치는가? | A–E, Always FALSE |
| RQ4 | 검색의 적용 범위와 오탐은 모델별로 어떻게 달라지는가? | 라벨 조합, 검색 유사도, 처리 경로, 테스트 분할 |

### 1.3 연구 범위 및 과업 정의

본 연구는 데이터셋의 정답 라벨을 기준으로 수행한 이진 분류 실험이다. 텍스트 TRUE/FALSE는 원본·변형 문장에 부여된 데이터셋 라벨이며, 외부 자료를 통한 독립적인 사실 검증 결과가 아니다. 이미지 REAL/FAKE는 실제 이미지와 AI 생성 이미지를 구분하는 라벨이다. 또한 텍스트와 이미지 사이의 의미적 일치 여부나 뉴스의 출처 신뢰도를 별도로 판별하지 않는다. 따라서 연구 결과는 본 데이터셋과 과업 설정의 범위 안에서 해석한다.

---

## 2. 데이터셋 및 실험 환경

### 2.1 데이터셋과 전처리

[MiRAGeNews 데이터셋](https://huggingface.co/datasets/anson-huang/mirage-news)을 사용하였다. 팀 저장소의 데이터 준비 코드를 통해 이미지 및 분할 정보를 확보하고, 이미지 평가에는 256 × 256 JPEG 정규화 버전을 사용하였다. 텍스트는 데이터 준비 메타데이터에 지정된 데이터셋 revision의 Parquet 파일에서 로드하였다.

| 데이터 | Train | Validation | Test |
|---|---:|---:|---:|
| 정규화 이미지 | 8,958 | 2,344 | 2,500 |
| 텍스트 | 10,000 | 2,500 | 통합 Test에 포함 |
| 통합 텍스트·이미지 문항 | — | — | 5,000 |

*표 1. 실험 당시 기록한 데이터 분할. 이미지는 정규화 완료 표본 기준이며, 최종 테스트 문항 수는 저장된 예측 CSV에서 확인하였다.*

이미지 Train은 REAL과 FAKE가 각각 4,479장, Validation은 각각 1,172장으로 구성되었다. Train은 검색 인덱스 구축에, Validation은 임계값 선택에 사용하였다. Test에서는 선정된 임계값을 고정하였다. 원본 데이터셋과 가중치는 저장소에 포함하지 않는다.

### 2.2 통합 테스트 구성 및 정답 정의

텍스트 라벨이 TRUE이고 이미지 라벨이 REAL인 경우에만 최종 TRUE로 정의한다. 나머지 세 조합은 모두 최종 FALSE이다.
''')
    add(table(['텍스트 정답','이미지 정답','최종 정답','문항 수'],[[*k.split('/'),'TRUE' if k=='TRUE/REAL' else 'FALSE',num(v[0])] for k,v in a['cases'].items()]+[['합계','—','—','5,000']]))
    add('''*표 2. 통합 테스트의 네 가지 진위 조합.*

텍스트와 이미지 개별 라벨은 각각 균형을 이루지만 최종 라벨은 TRUE 1,250개(25%), FALSE 3,750개(75%)로 불균형하다. 실험 당시 2,500개 고유 이미지와 1,660개 고유 텍스트가 사용된 것으로 기록하였다. 동일 입력의 중복 추론을 방지하기 위해 결정적 판정 결과를 캐싱하였다. 문항 수준 통계는 이러한 중복을 포함하므로 5,000개를 독립적인 관측으로 간주하지 않는다.

### 2.3 테스트 분할''')
    add(table(['분할 ID','뉴스 출처 / 생성 모델','문항 수'],[[s,SPLIT_NAMES.get(s,s),num(sum(v['final'][0]))] for s,v in a['splits'].items()]))
    add('''*표 3. 다섯 가지 테스트 분할. 분할당 500개 고유 이미지에 대응하는 1,000개 통합 문항.*

### 2.4 구현 환경

| 구분 | 설정 |
|---|---|
| 실행 환경 | Google Colab, NVIDIA Tesla T4 |
| 주요 라이브러리 | PyTorch 2.14.1, Transformers 5.24.1 |
| Qwen | `Qwen/Qwen3-VL-2B-Instruct`, bitsandbytes 4-bit NF4 |
| 이미지 임베딩 | `openai/clip-vit-base-patch32` (512차원) |
| 텍스트 임베딩 | `sentence-transformers/all-MiniLM-L6-v2` (384차원) |
| 위변조 탐지 모델 | `yermandy/GenD_CLIP_L_14` |
| 벡터 검색 | FAISS IndexFlatIP, L2 정규화 벡터, Top-5 |
| 생성 방식 | `do_sample=False` |
| 외부 웹 검색 / 모델 추가 학습 | 사용하지 않음 / 수행하지 않음 |

*표 4. 실험 당시 기록된 구현 환경.*

---

## 3. 시스템 설계 및 실험 방법

### 3.1 전체 판별 구조

각 모델 조합은 입력 뉴스의 텍스트와 이미지를 별도로 평가한다. 텍스트 판별기와 이미지 판별기의 선택은 실험 조건에 따라 달라지며, 두 결과를 동일한 규칙으로 통합한다.

```mermaid
flowchart TD
    A[News input] --> T[Text]
    A --> I[Image]
    T --> TC{Text method}
    TC --> T1[Qwen]
    TC --> T2[Top-5 labeled text retrieval + Qwen]
    TC --> T3[Selective Text RAG]
    I --> IC{Image method}
    IC --> I1[Qwen]
    IC --> I2[CLIP + FAISS Top-5]
    I2 --> G{Similarity and agreement pass?}
    G -->|Yes| R[Majority vote]
    G -->|No| D[GenD]
    T1 --> TP[Text prediction]
    T2 --> TP
    T3 --> TP
    I1 --> IP[Image prediction]
    R --> IP
    D --> IP
    TP --> F[AND decision]
    IP --> F
    F --> O[Final label]
```

### 3.2 일반 Qwen 판별 (Baseline)

텍스트와 이미지에 각각 판별 지시문을 적용한다. 텍스트는 TRUE 또는 FALSE, 이미지는 REAL 또는 FAKE를 출력하도록 구성하며, 지정된 라벨을 얻지 못하는 경우 UNKNOWN으로 처리한다. 텍스트와 이미지를 동시에 입력하여 상호 정합성을 판별하는 방식이 아니라 개별 추론 결과를 결합하는 방식이다.

### 3.3 Image RAG: 검색 기반 이미지 분류

학습 이미지의 CLIP 임베딩을 추출하고 L2 정규화한 벡터를 FAISS IndexFlatIP에 저장한다. 입력 이미지의 임베딩과 학습 이미지 벡터 사이의 내적은 정규화된 상태에서 코사인 유사도에 해당한다. 유사도가 높은 5개 이미지의 실제 라벨을 검색하여 REAL/FAKE 다수결을 계산한다.

검색된 상위 이웃의 라벨 일치율은 다수 클래스의 개수를 5로 나눈 값이며, 검색 신뢰도 기준은 Top-1 유사도와 라벨 일치율을 동시에 충족하는지로 정의한다. 여기서 신뢰도 기준은 운영상의 분기 조건이지 통계적으로 보정된 확률을 의미하지 않는다. 이 구현은 검색 이미지를 Qwen에 다시 입력하는 생성형 RAG가 아니라 최근접 이웃 기반 분류에 해당한다.

### 3.4 Image RAG + GenD의 조건부 판별

검색 유사도와 라벨 일치율이 모두 선정 기준을 충족하면 검색 기반 다수결을 그대로 사용한다. 그렇지 않으면 사전 학습된 GenD 모델을 호출하고 FAKE 클래스의 softmax 점수를 임계값과 비교한다.

```text
if top1_similarity >= 0.64 and label_agreement >= 0.60:
    image_prediction = majority_label(top_5)
else:
    image_prediction = FAKE if gend_fake_score >= 0.28 else REAL
```

GenD는 얼굴 위변조 탐지에 특화되어 있으므로 일반 뉴스 이미지에 대한 도메인 적합성은 별도 검증이 필요하다. 여기에서 비교하는 방법은 Qwen 이미지 판별에 RAG와 GenD를 추가하는 방식이 아니라, Qwen 이미지 판별기를 검색과 GenD의 조건부 결합으로 대체하는 방식이다.

### 3.5 Text RAG 및 선택적 적용

학습 뉴스 문장을 MiniLM으로 임베딩하고 정규화한 뒤 FAISS 검색 인덱스를 구성한다. 평가 문장의 Top-5 이웃 문장, 데이터셋 라벨 및 유사도를 Qwen 프롬프트의 참고 정보로 제공한다. Qwen은 검색된 문장과 평가 문장의 세부 차이를 고려하도록 지시받는다. 단순 라벨 다수결을 적용하지는 않는다.

Text RAG는 외부의 원문 기사나 독립적인 사실 검증 근거를 조회하지 않는다. 이에 따라 검색 유사도가 높더라도 평가 문장이 사실이라는 근거로 볼 수 없다. 선택적 Text RAG는 Top-1 유사도가 0.91 이상일 때만 RAG 판정 결과를 사용하고, 나머지는 일반 Qwen 판정으로 대체한다.

### 3.6 최종 통합 규칙

```text
if text_prediction == FALSE or image_prediction == FAKE:
    final_prediction = FALSE
elif text_prediction == TRUE and image_prediction == REAL:
    final_prediction = TRUE
else:
    final_prediction = UNKNOWN
```

허위 판정이 하나라도 존재할 경우 FALSE가 우선된다. 명시적인 허위 판정이 없으면서 UNKNOWN이 포함될 때는 최종 UNKNOWN으로 처리한다. 저장된 테스트 결과에는 UNKNOWN이 없었다.

### 3.7 비교 조건

| 모델 | 텍스트 판별기 | 이미지 판별기 | 비교 목적 |
|---|---|---|---|
| A | Qwen | Qwen | 기준선 |
| B | Qwen | Image RAG + GenD | 이미지 판별기 변경 |
| C | Text RAG + Qwen | Qwen | 텍스트 검색 적용 |
| D | Text RAG + Qwen | Image RAG + GenD | 두 변경을 모두 적용 |
| E | Selective Text RAG + Qwen | Image RAG + GenD | 선택적 텍스트 검색 적용 |
| Always FALSE | — | — | 최종 클래스 불균형 기준선 |

*표 5. 모델 조합 및 단순 다수 클래스 기준선. A–E는 동일한 테스트 문항에서 비교한다.*

---

## 4. Validation 실험과 임계값 선정

> **자료 상태:** 이 절의 Validation 수치는 당시 Colab 출력에서 기록한 요약값이다. 런타임 초기화 후 개별 Validation 예측과 전체 Grid Search 결과는 복구되지 않았다. 5절 이후 Test 지표는 GitHub에 저장된 5,000문항별 예측으로부터 재계산하였다. Validation ROC 곡선과 탐색 히트맵은 원자료가 없어 제시하지 않는다.

### 4.1 이미지 임계값 탐색

Validation 이미지 2,344장을 대상으로 Image RAG와 GenD의 출력 점수를 수집하고 임계값을 탐색하였다. 정확도가 높은 조합을 우선하며, 정확도가 같을 경우 RAG 사용률이 높은 조합을 우선하였다.

| 파라미터 | 탐색 범위 | 선정값 |
|---|---|---:|
| Top-1 유사도 | 0.00, 0.60–1.00 (간격 0.01), 1.01 | 0.64 |
| 라벨 일치율 | 0.60, 0.80, 1.00 | 0.60 |
| GenD FAKE 점수 | 0.00–1.00 (간격 0.01) | 0.28 |

| 모델 | Validation Accuracy |
|---|---:|
| Image RAG 단독 | 79.44% |
| GenD 단독 (임계값 0.50) | 51.83% |
| GenD 단독 (탐색 최적값) | 52.30% |
| Image RAG + GenD | 79.56% |

*표 6–7. 이미지 Validation 탐색 설정과 당시 요약 결과.*

선정된 Hybrid 설정의 Validation RAG 사용률은 약 99.45%, GenD 사용률은 약 0.55%였다. GenD의 단독 ROC-AUC는 약 0.5075로 기록되어 해당 검증 분할에서 점수 순위에 기반한 두 클래스 분리 능력이 낮았다. Hybrid Accuracy와 RAG 단독 Accuracy의 차이는 약 0.13%p(반올림 전 기준)로 작으며, 이 결과만으로 GenD 결합의 일반적인 이득을 주장할 수 없다.

### 4.2 텍스트 임계값 탐색

Validation 텍스트 2,500개를 대상으로 일반 Qwen과 Text RAG를 평가하였다. 선택적 RAG의 유사도 기준은 0.00, 0.50–1.00(간격 0.01), 1.01에서 탐색하였으며, 정확도 동률에서는 RAG 사용률이 낮은 조합을 우선하였다.

| 모델 | Validation Accuracy |
|---|---:|
| Qwen | 62.80% |
| Text RAG | 57.64% |
| Selective Text RAG | 62.84% |

*표 8. 텍스트 Validation 결과(당시 기록).* 

선정된 기준은 0.91로, Validation에서 7개 문항(0.28%)에 RAG가 적용되었고 일반 Qwen 대비 정답 수가 1개 증가하였다. Train과 Validation 사이에서 공백·대소문자를 정규화한 동일 문장은 발견되지 않았으며 Top-1 유사도가 0.95 이상인 문항은 4개로 기록되었다. 단, 이는 동일 사건이나 의미상 중복, Train–Test 중복 여부까지 검증한 결과는 아니다.

---

## 5. 평가 방법

텍스트 및 통합 판정에서는 FALSE를, 이미지 판정에서는 FAKE를 Positive로 정의한다. 따라서 Recall은 허위 콘텐츠 탐지율이며 FPR은 실제 정상 콘텐츠가 허위로 분류되는 비율이다.

| 지표 | 계산식 및 해석 |
|---|---|
| Accuracy | (TP + TN) / N : 전체 정답 비율 |
| Precision | TP / (TP + FP) : 허위 판정 중 실제 허위 비율 |
| Recall | TP / (TP + FN) : 실제 허위 중 탐지한 비율 |
| F1 | 2TP / (2TP + FP + FN) : 허위 클래스 F1 |
| Macro F1 | (F1 허위 + F1 정상) / 2 : 클래스별 F1에 동일 가중치 |
| Specificity | TN / (TN + FP) : 정상 콘텐츠 정분류율 |
| Balanced Accuracy | (Recall + Specificity) / 2 : 클래스별 정분류율 평균 |
| FPR | FP / (FP + TN) : 정상 콘텐츠 오탐률 |
| FNR | FN / (FN + TP) : 허위 콘텐츠 미탐률 |

*표 9. 평가 지표 정의. 분모가 0인 클래스별 F1은 0으로 처리한다.*

최종 라벨의 75%가 FALSE이므로 Accuracy만으로는 편향된 분류기를 평가하기 어렵다. 본 보고서에서는 Accuracy와 함께 Balanced Accuracy, Macro F1, FPR을 중요하게 해석한다. 모든 테스트 성능은 문항 단위 점추정치이며, 반복되는 이미지 및 문장으로 인한 종속성을 고려해 독립표본 가정에 기반한 신뢰구간이나 유의성 검정은 제시하지 않는다.

---

## 6. 실험 결과

### 6.1 이미지 판별 성능 (RQ1)
''')
    add(metric_table(IMAGE_NAMES,a['image'],keys))
    add('*표 10. 이미지 개별 판별 성능. 통합 Test 5,000문항 기준.*')
    add(fig(3,'이미지 판별 방식별 Accuracy, Precision, Recall, F1 및 Macro F1'))
    add('''Image RAG + GenD는 일반 Qwen보다 Accuracy가 10.12%p, Macro F1이 17.42%p 증가하였다. 특히 일반 Qwen이 놓쳤던 AI 생성 이미지에 대한 Recall은 16.24%에서 71.84%로 증가했다. 그러나 실제 이미지에 대한 FPR 역시 8.96%에서 44.32%로 증가하였다. 즉 AI 생성 이미지를 더 많이 탐지하는 대신 실제 이미지도 더 많이 허위로 판정하는 변화가 나타났다.

이 비교는 이미지 판별기를 교체한 효과를 나타낸다. Test에서 Image RAG 단독 및 GenD 단독을 동일 문항 전체에 적용한 결과가 없으므로, 어느 구성 요소가 개선을 일으켰는지 분리해 판단할 수 없다.

### 6.2 텍스트 판별 성능 (RQ2)''')
    add(metric_table(TEXT_NAMES,a['text'],keys))
    add('*표 11. 텍스트 개별 판별 성능. 통합 Test 5,000문항 기준.*')
    add(fig(2,'일반 Qwen, 전체 Text RAG, 선택적 Text RAG의 텍스트 판별 성능'))
    add('''Text RAG 적용 시 Accuracy는 64.56%에서 56.52%로, Macro F1은 63.31%에서 49.93%로 감소하였다. Recall은 83.04%에서 92.80%로 증가했으나 정상 텍스트에 대한 FPR이 53.92%에서 79.76%로 증가하였다. 즉 유사 사례를 제공하는 방식은 허위 판단을 증가시켰지만 두 클래스를 균형 있게 구분하는 성능은 낮아졌다.

선택적 RAG의 Accuracy는 64.64%로 일반 Qwen 대비 0.08%p 증가하였다. 실제 적용 문항 수가 극히 적다는 점을 고려하면 개선 폭을 일반화할 수 없다.

### 6.3 통합 판별 성능 (RQ3)''')
    add(metric_table(MODELS+['Always FALSE'],a['overall'],keys))
    add('*표 12. 다섯 가지 모델과 다수 클래스 기준선의 최종 판별 성능.*')
    add(fig(1,'전체 모델의 Accuracy, Balanced Accuracy, Macro F1 비교'))
    add('''모델 D는 실험 모델 중 Accuracy(74.68%)와 허위 클래스 F1(85.03%)이 가장 높았다. 그러나 모델 A보다 Balanced Accuracy는 6.04%p, Macro F1은 7.72%p 낮았으며, 모든 문항을 FALSE로 분류하는 기준선(Accuracy 75.00%)도 넘지 못했다. 반면 A는 Balanced Accuracy 59.53%와 Macro F1 59.24%로 실험 모델 중 가장 높았다.

모델 E는 B보다 최종 정답 문항이 2개 많았으나, 두 모델의 차이는 0.04%p에 불과하다. 따라서 최종 정확도의 증가만으로 모델 D 또는 E를 더 우수한 진위 판별기로 선정하기는 어렵다. 실제 적용 시 정상 콘텐츠를 허위로 분류하는 비용과 허위 콘텐츠를 놓치는 비용을 함께 고려해야 한다.

### 6.4 Confusion Matrix와 정상 콘텐츠 오탐''')
    add(table(['모델','TP','TN','FP','FN','Specificity','FNR'],[[n,*map(num,c),pct(measures(c)['Specificity']),pct(measures(c)['FNR'])] for n,c in zip(MODELS+['Always FALSE'],a['overall'])]))
    add('*표 13. 최종 예측의 혼동행렬 원소와 정상 정분류율, 허위 미탐률.*')
    add(fig(4,'모델별 Confusion Matrix — 행은 실제 라벨, 열은 예측 라벨'))
    add(fig(11,'허위 탐지율(Recall), 정상 오탐률(FPR), 정상 정분류율(Specificity)'))
    add('''A에서 D로 변경하면 실제 허위 문항의 정답 수가 2,911개에서 3,595개로 684개 증가하지만, 실제 정상 문항의 정답 수는 518개에서 139개로 379개 감소한다. 두 변화의 합은 전체 정답 305개 증가와 일치한다. D는 정상 문항 1,250개 중 1,111개를 FALSE로 분류하였다. 이는 최종 정확도 증가가 정상 판별 능력의 개선을 의미하지 않음을 구체적으로 보여준다.

### 6.5 진위 조합별 오류 분석 (RQ4)''')
    add(table(['텍스트 / 이미지','문항 수',*MODELS],[[k,num(v[0]),*[pct(div(c,v[0])) for c in v[1:]]] for k,v in a['cases'].items()]))
    add('*표 14. 네 가지 정답 조합별 최종 Accuracy.*')
    add(table(['텍스트 / 이미지',*MODELS],[[k,*[f'{num(c)} / {num(v[0])}' for c in v[1:]]] for k,v in a['cases'].items()]))
    add('*표 15. 네 가지 정답 조합별 정답 수 / 전체 문항 수.*')
    add(fig(5,'텍스트와 이미지 진위 조합별 최종 Accuracy'))
    add('''세 가지 최종 FALSE 조합에서 D는 A보다 높은 정확도를 보였다. 특히 텍스트가 TRUE이고 이미지가 FAKE인 조합은 62.08%에서 93.84%로 증가하였다. 반면 텍스트와 이미지가 모두 정상인 조합은 41.44%에서 11.12%로 감소하였다. 정상 문항을 TRUE로 판정하려면 두 판별기가 모두 정상으로 응답해야 하므로 개별 판별기의 오탐이 최종 판정에 전파된다. 이 설명은 AND 규칙의 구조적 특성이며, 오탐의 모든 원인을 실험적으로 분리한 것은 아니다.

### 6.6 데이터셋 분할별 성능

분할별 성능은 뉴스 출처와 이미지 생성 방식이 함께 달라지는 상황에서 모델의 변화가 일관적인지 확인하기 위해 산출하였다.''')
    for label,key in [('최종 Accuracy','Accuracy'),('최종 Balanced Accuracy','Balanced Acc.'),('최종 FPR','FPR')]:
        add(f'**{label}**\n\n'+table(['분할',*MODELS],[[s,*[pct(measures(c)[key]) for c in v['final']]] for s,v in a['splits'].items()]))
    add(fig(6,'다섯 가지 테스트 분할의 최종 Accuracy'))
    add('**개별 판별기 Accuracy**\n\n'+table(['분할','Qwen Text','Text RAG','Selective Text RAG','Qwen Image','Image Hybrid'],[[s,*[pct(measures(c)['Accuracy']) for c in v['text']+v['image']]] for s,v in a['splits'].items()]))
    add('''*표 16–19. 분할별 최종 지표 및 개별 판별 성능. 각 분할 1,000문항.*

이미지 Hybrid의 정확도 개선은 모든 분할에서 일관되지는 않았다. NYT/Midjourney와 BBC·CNN/SDXL 분할에서는 증가했으나 BBC·CNN/DALL-E 분할에서는 일반 Qwen보다 낮았다. 또한 분할별 최종 Accuracy는 B·D 등의 순위가 달라진다. 이러한 결과는 데이터 분포에 따라 판별기가 다르게 반응한다는 가능성을 보여주지만, 뉴스 출처와 생성 모델을 독립적으로 통제한 실험이 아니므로 특정 생성 모델의 영향이라고 단정할 수 없다.

### 6.7 기준선 대비 문항별 판정 변화''')
    add(table(['모델','오답 → 정답','정답 → 오답','둘 다 정답','둘 다 오답','정답 순증'],[[n,*map(num,c),f'{c[0]-c[1]:+,}'] for n,c in zip(MODELS[1:],a['improvement'])]))
    add('*표 20. 동일 문항에서 A와 각 비교 모델의 정답 여부 변화.*')
    add(fig(10,'기준선 A 대비 정답으로 개선된 문항과 오답으로 악화된 문항'))
    add('''D는 A의 오답 중 804문항을 정답으로 변경하였지만 A가 정답이었던 499문항을 오답으로 변경하였다. 이는 개별 모델을 교체할 때 새로운 오류도 함께 발생하며, 전체 정답 순증 305개만으로는 이러한 오류 이동을 확인하기 어렵다는 점을 보여준다.

---

## 7. 검색 및 조건부 판별 분석

### 7.1 이미지 판별 처리 경로''')
    add(table(['처리 경로','문항 수','전체 비율','정답 수','경로 내 Accuracy'],[[s,num(c[0]),pct(c[0]/5000),num(c[1]),pct(div(c[1],c[0]))] for s,c in a['stages'].items()]))
    add('*표 21. 통합 테스트에서 Image Hybrid의 처리 경로별 성능.*')
    add(fig(7,'RAG와 GenD의 처리 비율 및 각 경로에 배정된 문항의 정확도'))
    add('''Hybrid는 테스트의 95.12%에서 RAG를, 4.88%에서 GenD를 사용하였다. GenD 경로의 정확도는 69.67%였으나 이는 배정된 244문항의 정확도이며 전체 Test에 대한 GenD 단독 성능이 아니다. RAG 경로와 GenD 경로의 평가 대상이 서로 다르므로 경로별 정확도를 이용해 두 모델의 우열을 직접 비교할 수 없다.

Validation의 GenD 사용률 약 0.55%와 Test의 4.88%는 평가 분할에서 선정 조건이 충족되는 정도가 달랐음을 보여준다. 원자료가 복구되지 않아 해당 차이의 세부 원인은 확인하지 못했다.

### 7.2 텍스트 검색 유사도 분포''')
    add(fig(8,'Top-1 텍스트 검색 유사도 분포'))
    add(table(['Top-1 유사도 구간','문항 수','전체 비율','Qwen Accuracy','Text RAG Accuracy','Selective Accuracy'],[[b,num(c[0]),pct(c[0]/5000),*[pct(div(v,c[0])) if c[0] else '—' for v in c[1:]]] for b,c in zip(BIN_NAMES,a['similarity'])]))
    add('*표 22. 검색 유사도 구간별 문항 수와 텍스트 판별 정확도. 구간은 하한 포함, 상한 미포함.*')
    add(fig(9,'Top-1 유사도 구간별 텍스트 Accuracy와 각 구간의 문항 수'))
    add(f'''전체 문항 중 3,802개(76.04%)에서 가장 유사한 학습 문장과의 코사인 유사도가 0.50 미만이었다. 특히 이 구간에서 Text RAG의 정확도가 일반 Qwen보다 낮았다. 반면 일부 높은 유사도 구간에서 RAG 정확도가 높게 나타났으나, 구간별 표본 수가 크게 다르며 유사도만으로 일관된 성능 증가가 나타나지는 않았다.

선택적 Text RAG는 0.91 이상인 {a['selective']}문항(0.16%)에만 적용되었다. 유사도 0.90 이상 구간은 모두 8문항이며, 일반 Qwen의 정답 2개가 Text RAG에서는 6개였다. 전체 텍스트 정확도의 증가는 4문항에 해당한다. 이 구간의 표본 수가 매우 적고 동일 문장이 반복될 수 있으므로, 높은 유사도에서 RAG가 항상 유효하다고 일반화할 수 없다.

---

## 8. 논의 (Discussion)

### 8.1 이미지 검색의 효과와 GenD의 기여도

이미지 판별 결과에서 Hybrid는 일반 Qwen보다 높은 Accuracy와 Macro F1을 기록하였다. 학습 이미지의 유사도와 라벨을 활용하는 방식이 본 데이터셋의 이미지 판별에 유용할 가능성을 보여주는 결과다. 그러나 본 실험은 Qwen 이미지 판별을 Hybrid로 대체한 비교이므로, 개선을 RAG 또는 GenD 단일 요소의 효과로 해석할 수 없다. 특히 Validation에서는 RAG 단독과 Hybrid의 차이가 작았고 GenD 단독 AUC도 낮았다. 일반 뉴스 이미지와 얼굴 위변조 탐지 모델 사이의 도메인 차이가 한 가지 가능한 설명이지만, 별도 통제 실험으로 확인된 원인은 아니다.

### 8.2 텍스트 RAG의 한계

텍스트 검색은 의미적으로 비슷한 학습 문장과 그 라벨을 제공하지만 평가 대상 사건의 실제 발생 여부를 확인하는 근거를 보장하지 않는다. 서로 다른 사건을 설명하는 문장이나 원본·변형 문장이 의미적으로 가까울 수 있으며, 검색 결과의 라벨이 평가 문장 자체의 정답과 일치한다는 보장도 없다. 이번 실험에서 나타난 Text RAG의 오탐 증가와 낮은 유사도 구간의 성능 하락은 이와 일관되지만, 원인 규명을 위해서는 검색된 사례의 관련성과 정확한 근거 여부, 프롬프트의 영향 등을 분리해 분석해야 한다.

### 8.3 AND 통합 규칙 및 평가 지표의 영향

두 입력이 모두 정상이어야 최종 TRUE가 되는 과업에서는 개별 판별기 중 하나의 오탐도 최종 오탐을 발생시킨다. 반대로 최종 FALSE 문항에서는 한쪽의 허위 판정만으로 정답을 얻을 수 있다. 따라서 개별 판별기의 Recall을 증가시키는 변화는 최종 FALSE 문항의 정확도를 높이면서 정상 콘텐츠의 판별 정확도를 낮출 수 있다. 본 실험의 최종 라벨 비율(1:3)은 이러한 변화가 Accuracy에 크게 반영되는 조건을 형성한다. 이에 따라 Accuracy 외에 정상 정분류율, Balanced Accuracy 및 Macro F1을 함께 보고하는 것이 중요하다.

---

## 9. 연구의 한계 및 후속 실험

| 한계 | 후속 실험 제안 |
|---|---|
| 이미지 구성 요소의 효과를 분리하지 못함 | 동일 평가 조건에서 Qwen, Image RAG 단독, GenD 단독, Hybrid를 비교 |
| 텍스트 검색이 사실 검증 근거를 보장하지 않음 | 원문 기사·검증된 출처에 기반한 근거 검색과 라벨 사례 검색을 비교 |
| 정상 콘텐츠 오탐 증가 | Validation에서 허용 FPR 또는 Balanced Accuracy를 기준으로 임계값을 선정하고 새 Test로 검증 |
| 정규화 이미지만 평가함 | 원본과 정규화 이미지의 성능을 동일 표본에서 비교 |
| 데이터 중복 검증이 불완전함 | Train–Test의 동일 문장·이미지 및 사건 단위 중복을 검토 |
| 반복 문항으로 인해 관측 간 종속성이 존재함 | 고유 입력 또는 사건 단위 통계와 적절한 그룹 단위 불확실성 평가를 추가 |
| Validation 및 추론 시간 원자료가 복구되지 않음 | 재현 실행 시 점수, 탐색 결과, 시간, 모델·데이터 revision을 별도 저장 |

*표 23. 실험 한계와 향후 검증 계획. 후속 실험은 아직 수행하지 않았다.*

기존 Test 결과를 바탕으로 새로운 임계값을 선택하고 동일 Test로 개선을 주장하지 않는다. 추가 최적화는 별도의 검증 데이터에서 수행한 뒤 새로운 평가 분할에서 확인하는 것이 바람직하다.

## 10. 결론

본 연구에서는 MiRAGeNews를 이용하여 Qwen 기반의 텍스트·이미지 독립 판별과 검색 기반 접근을 비교하였다. 이미지 판별에서는 Image RAG와 GenD를 결합한 방법이 일반 Qwen보다 높은 Accuracy와 Macro F1을 보였지만 실제 이미지 오탐도 증가하였다. 텍스트 판별에서는 전체 Text RAG 적용이 Accuracy와 Macro F1을 낮추었으며, 선택적 RAG는 사용 대상이 매우 제한적이었다.

최종 통합 모델의 Accuracy와 허위 클래스 F1은 증가했으나, Balanced Accuracy와 Macro F1은 감소하였다. 이는 데이터셋의 최종 클래스 불균형과 AND 판정 규칙을 함께 고려해야 함을 보여준다. 연구 질문에 대한 결론은 검색 기반 접근이 이미지 과업에서 유용할 가능성이 있지만 모든 입력 유형에서 일관된 성능 개선을 보장하지 않으며, 전체 진위 판별의 개선을 위해서는 정상 콘텐츠에 대한 오탐 감소와 검색 근거의 품질 검증이 필요하다는 것이다.

---

## 부록 A. 재현 방법 및 산출물

### A.1 저장된 예측 결과의 재분석 (CPU 가능)

이 보고서의 Test 지표는 저장된 [final_predictions.csv](final_predictions.csv)를 기준으로 재계산하였다. 기존 상세 통계와 그래프 생성 스크립트를 사용하여 결과를 검토할 수 있다. 모델 추론은 필요하지 않다.

```bash
pip install pandas numpy matplotlib
python reports/plot_results.py
python reports/build_qwen_readme.py --root .
```

### A.2 전체 추론 재현 (GPU 필요)

1. 팀 저장소 [main 브랜치의 데이터 준비 코드](https://github.com/Grow22/DeepLearning_6team/tree/main/data_preparation)를 확보하고 `data_preparation/prepare_all.py`를 실행한다.
2. Colab GPU 환경에서 `experiment.ipynb`의 모델 로딩 및 검색 인덱스 구축 부분을 실행한다.
3. Validation 임계값 탐색을 수행하고 선택된 설정을 기록한다.
4. 동일한 데이터 분할에서 A–E의 테스트를 수행하여 문항별 예측을 저장한다.
5. 저장된 예측을 바탕으로 상세 지표와 그래프를 재계산한다.

원래 실행에 사용된 모든 라이브러리와 모델 revision이 완전히 고정된 것은 아니며, 독립적인 전체 재실행은 아직 확인하지 않았다. 노트북의 이전 실험 관련 셀은 실행하지 않아야 한다.

### A.3 산출물 목록

| 경로 | 설명 |
|---|---|
| [experiment.ipynb](experiment.ipynb) | Colab 실험 노트북 |
| [final_predictions.csv](final_predictions.csv) | 5,000문항별 정답과 모델별 예측 |
| [final_summary.csv](final_summary.csv) | 기존 최종 성능 요약 |
| [case_summary.csv](case_summary.csv) | 진위 조합별 성능 |
| [split_summary.csv](split_summary.csv) | 데이터 분할별 성능 |
| [reports/data/detailed_metrics.csv](reports/data/detailed_metrics.csv) | 최종 판별 지표와 혼동행렬 원소 |
| [reports/data/text_metrics.csv](reports/data/text_metrics.csv) | 텍스트 개별 지표 |
| [reports/data/image_metrics.csv](reports/data/image_metrics.csv) | 이미지 개별 지표 |
| [reports/data/case_details.csv](reports/data/case_details.csv) | 진위 조합별 정답 수 및 정확도 |
| [reports/data/split_details.csv](reports/data/split_details.csv) | 분할별 상세 지표 |
| [reports/data/image_stage_details.csv](reports/data/image_stage_details.csv) | 이미지 조건부 판별 통계 |
| [reports/data/text_similarity_details.csv](reports/data/text_similarity_details.csv) | 유사도 구간별 텍스트 판별 성능 |
| [reports/data/improvement_details.csv](reports/data/improvement_details.csv) | 기준선 대비 정답·오답 변화 |
| [reports/figures/](reports/figures/) | 상세 분석 그래프 11개 |
| [reports/plot_results.py](reports/plot_results.py) | 그래프 생성 코드 |
| [reports/build_qwen_readme.py](reports/build_qwen_readme.py) | README 생성 코드 |

## 참고 자료

- [MiRAGeNews 데이터셋](https://huggingface.co/datasets/anson-huang/mirage-news)
- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [GenD 공식 저장소](https://github.com/yermandy/GenD) · [GenD CLIP-L/14](https://huggingface.co/yermandy/GenD_CLIP_L_14)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FAISS](https://github.com/facebookresearch/faiss)

*본 문서는 실험 보고서 초안이며, 저장된 Test 결과와 실험 당시 기록한 Validation 요약을 구분하여 작성하였다.*''')
    return '\n\n'.join(parts)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd(),help='Repository root')
    args=parser.parse_args()
    root=args.root.resolve()
    df=pd.read_csv(root/'final_predictions.csv',dtype=str)
    a=aggregate(df)
    missing=[n for n in FIGURES if not (root/'reports'/'figures'/n).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing figures: {missing}. Run plot_results.py first.')
    content=render(a)
    assert content.count('](reports/figures/')==12 # 11 figures and one directory link
    path=root/'README.md'
    path.write_text(content,encoding='utf-8')
    print('README 생성 완료:',path)
    print(f'Test {len(df):,}문항 검증 | 그래프 {len(FIGURES)}개 연결 | {len(content):,}자')
    print('GitHub에는 아직 업로드하지 않았습니다.')

if __name__=='__main__':
    main()
