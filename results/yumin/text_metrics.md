# 글 판정: 기사 글(사실) vs 지어낸 글(거짓) (yumin)

- 시험 데이터: `data/ai_photos/cross_test.csv`의 글이에요. split마다 500개(기사 글 250 + GPT-4가 지어낸 글 250)예요.
  - 같은 글이 여러 split에 나오기도 해요 (BBC 글은 test2·test4에 같이 나와요). 그래서 서로 다른 글은 1,660개예요.
- 정답 `text_fake`: 0 = 기사 글, 1 = 지어낸 글. 채점에만 써요.
- 지표: AUC, 정확도, FPR(기사 글을 거짓으로 잘못 판정), TPR(지어낸 글을 잡아냄)
- 웹 검색 사용 여부는 방법마다 표에 적었어요.

## 1. 검색 없는 기준 모델: DeBERTa-v3-base 미세조정 (웹 검색 안 씀)

- 학습: MiRAGeNews train 글 10,000개 (train과 test에 겹치는 글 0개 확인)
- 설정: 3 epoch, lr 2e-5, batch 32, 최대 128 토큰, seed 0, GPU 1에서 약 3분
- 임계값: validation 2,500개에서 한 번 정한 0.4219를 모든 test에 그대로 적용

| split | 개수 | AUC | 정확도 | FPR | TPR |
|---|---|---|---|---|---|
| validation | 2,500 | 0.980 | 0.943 | 0.039 | 0.925 |
| test1 NYT | 500 | 0.993 | 0.966 | 0.048 | 0.980 |
| test2 BBC | 500 | 0.964 | 0.804 | **0.380** | 0.988 |
| test3 CNN | 500 | 0.969 | 0.906 | 0.144 | 0.956 |
| test4 BBC | 500 | 0.966 | 0.796 | **0.400** | 0.992 |
| test5 CNN | 500 | 0.970 | 0.900 | 0.144 | 0.944 |
| **test 전체** | 2,500 | **0.970** | **0.874** | 0.223 | 0.972 |

해석
- 사실 내용을 확인하지 않고 **말투만 보고도** AUC 0.97이 나와요. GPT-4가 쓴 글에는 티가 나는 문체가 있다는 뜻이에요.
- 하지만 **BBC 기사 글의 38~40%를 거짓으로 잘못 봐요.** train이 NYT 글뿐이라 BBC 문체를 "낯설다 = 지어냈다"로 받아들인 것 같아요. 사진 쪽에서 본 문제(학습에 없는 출처에 약함)와 같아요.
- 실제 SNS 카드뉴스는 사람이 쓴 거짓 글도 많아요. 그래서 문체만 보는 이 모델이 그대로 통한다고 보기는 어려워요. 그래서 기준점으로만 써요.

## 2. Gemini (LLM) 판정

### 모델 사정 (2026-11-27 확인)

- 팀에서 말한 `gemini-2.5-flash`는 이제 **새 사용자에게 제공되지 않아요** (404, `gemini-3.8-flash`를 쓰라는 안내).
- `gemini-3.8-flash`는 검색 없이는 무료로 돼요.
- **구글 검색(grounding)을 붙이면 무료 키로는 429(한도 초과)가 나요.** 다른 flash 모델들도 같았어요. 무료 등급에 검색 기능이 없는 것 같아요.
- Gemini API의 검색 도구는 "이 사이트 빼고 검색" 옵션을 받지 않아요 (400 오류). 그래서 정답 사이트는 스크립트에서 걸러요 (아래).

### 정답 사이트 제외 방법 (`text_check/gemini_check.py`)

1. 프롬프트에서 데이터셋·코드·논문 사이트를 쓰지 말라고 하고, 검색어에 `-site:huggingface.co -site:github.com -site:arxiv.org ... -MiRAGeNews`를 붙이게 해요.
2. 답이 오면, 실제로 참고한 검색 결과와 검색어를 확인해요. Hugging Face·GitHub·arXiv·ACL Anthology·Papers with Code·Kaggle 같은 사이트나 "MiRAGeNews"라는 말이 있으면 다시 물어요 (최대 2번).
3. 그래도 걸리면 `leaked=1`로 표시하고 채점에서 빼요. 뺀 개수는 따로 보고해요.

### 검색 없는 Gemini 3.8 Flash (웹 검색 안 씀, 진행 중)

- 판정 기준: 모델이 낸 "거짓일 확률" 0.5 (validation으로 정하지 않은 고정값)
- 글 14개(split 기준 25문항)를 물어봤어요. 판정을 낸 23문항은 모두 맞혔어요. 나머지 2문항은 "판정 불가"였어요.
- **무료 키의 하루 한도가 아주 작아요.** 확인용 호출까지 합쳐 20번 안팎에서 막혔어요 (429). 이 속도면 글 1,660개에 몇 달이 걸려요. 그래서 무료로는 전체 평가가 어려워요.
- 주의: 이 모델은 2024년 공개된 MiRAGeNews 데이터 자체를 학습 중에 봤을 수도 있어요. 검색 없이 모델 머릿속 지식만 쓰기 때문에 이건 걸러낼 방법이 없어요.

## 3. 무료 RAG: 위키백과 + Llama-3.1-8B-Instruct (우리 GPU 1)

- 순서: Llama가 검색어를 만들어요 → 위키백과 API로 문서 3개의 요약을 가져와요 → Llama가 근거와 글을 읽고 real/fake를 판정해요.
- 점수: 답의 첫 단어가 "fake"일 확률이에요.
- 정답 사이트: 위키백과만 검색해서 데이터셋·논문 페이지는 나오지 않아요. 그래도 "MiRAGeNews" 같은 말이 든 문서는 버려요.
- 반칙 방지: 설정은 **validation 글 300개(무작위, NYT)**로만 비교했어요. test는 아직 돌리지 않았어요.

### validation 300개 결과 (AUC)

| 방법 | 웹 검색 | AUC |
|---|---|---|
| DeBERTa (말투만, 같은 300개) | 안 씀 | **0.969** |
| Llama, 검색 없이 | 안 씀 | 0.801 |
| Llama + 위키백과 | 위키백과 | 0.764 |
| Llama + 위키백과 + "사실 먼저 비교 후 판정" (문서 1,500자) | 위키백과 | 0.678 |
| Llama + Guardian 기사 본문 (2026-11-30) | Guardian API | 0.749 |
| Llama + Guardian, 검색 없이 판정과 합침 (5겹 교차) | Guardian API | 0.774 |
| DeBERTa + Llama 검색 없이 (5겹 교차로 합침) | 안 씀 | 0.971 |
| Qwen3-4B-Instruct-2507, 검색 없이 | 안 씀 | 0.649 |
| Qwen3-4B + Guardian (Llama와 같은 검색 결과) | Guardian API | 0.718 |
| Qwen3-14B (생각 모드 끔), 검색 없이 | 안 씀 | 0.738 |
| **Qwen3-14B + Guardian** (Llama와 같은 검색 결과) | Guardian API | **0.761** |

- Qwen3는 transformers 4.51 이상이 필요해서, `C:\DL_DEEPFAKE\venv_qwen` 가상환경(`--system-site-packages`, transformers 4.57)에서 돌렸어요. 팀 공용 환경(4.45)은 그대로예요. TensorFlow 충돌을 피하려고 `USE_TF=0`을 줬어요.
- Qwen3는 Guardian 근거를 붙이면 올랐어요 (4B +0.07, 14B +0.02). Llama 8B는 떨어졌어요. 근거를 다루는 능력이 모델마다 달라요.

해석
- **위키백과 근거를 붙이면 오히려 떨어졌어요.** 위키백과 요약에는 큰 사건의 배경만 있고, 기사 속 구체적인 사실(누가 석방됐는지, 몇 명인지)은 거의 없어요. 관련 없는 근거가 8B 모델을 헷갈리게 했어요.
- "사실 먼저 비교" 방식은 Llama 8B가 근거와 맞지 않는데도 "맞는다"고 하거나, 반대로 거의 다 "fake"라고 해서 더 나빠졌어요.
- **Guardian 기사로 바꿔도 검색 없이(0.801)보다 낮았어요 (0.749).**
  - 방법: Llama가 고유명사 위주 검색어 3~5개를 만들어요 → 모든 단어를 포함하는 일반 기사(라이브 블로그 제외)를 관련도 순으로 찾아요 → 글과 단어가 적게 겹치는 기사는 버려요 → 본문에서 글과 많이 겹치는 문장 4개를 근거로 써요.
  - 300개 중 247개에서 근거 기사를 찾았지만, 대부분 같은 사건이 아니었어요. validation 글은 NYT 사진 설명이라 브루클린 화재처럼 지역 소식이 많아요. 영국 신문인 Guardian에는 그런 기사가 거의 없어요.
  - 근거가 들어가면 Llama 8B가 거의 다 "real"로 답해요 (거짓 글을 잡은 비율 11%). 다른 사건의 기사도 "맞는 근거"로 받아들이는 것 같아요.
  - Guardian 무료 키는 하루 500번이에요. 검색 결과는 `data/rag_cache/guardian.json`에 저장해 다시 써요. 기사 본문은 저작권이 있어서 깃에 올리지 않아요.
- 같은 조건에서 장성준 님의 Claude Haiku 5.5 + 웹 검색은 test 1,660개에서 AUC 0.918이었어요 (비용 $34.42). **좋은 RAG에는 실제 뉴스 기사를 찾는 검색과 더 강한 모델이 필요해요.**
- Qwen3-4B도 시험하려 했지만, 설치된 transformers 4.45가 Qwen3를 지원하지 않아 못 했어요. 다른 학습 환경이 깨질 수 있어서 transformers를 올리지 않았어요.

## 4. 통일 평가 세트에서 Guardian RAG + Qwen3-8B (Ollama, GPU 1)

| 세트 | 글 수 | 프롬프트 | AUC |
|---|---|---|---|
| val 부분 세트 (종류마다 60문항) | 291 | v1 | **0.744** |
| val 부분 세트 | 291 | v2 (오판 줄이는 규칙) | 0.693 |
| **test 전체** | **1,650 / 1,660** | v1 | **0.723** |
| (참고) Claude Haiku 5.5 + 웹 검색, test | 1,660 | - | 0.918 |

test 전체, 기준값별 (기준값은 val 글 291개에서만 정함)

| 기준값 | 사실 글 오판 (824개) | 거짓 글 잡음 (826개) |
|---|---|---|
| 0.5 | 30.0% | 63.8% |
| 0.9976 (val 오판 10%) | 13.5% | 40.3% |
| 0.9998 (val 오판 5%) | 8.9% | 28.5% |

- v2는 val에서도 v1보다 낮아서 v1을 써요.
- 10개는 Guardian 하루 한도 때문에 아직이에요. 이어서 돌리기: `python results/yumin/text_check/rag_ollama_v2.py --set testfull --prompt v1` (Ollama `qwen3:8b` 필요)
- 파이프라인에 넣은 결과: `pipeline/metrics_final_by_m2.md`

## 파일

| 파일 | 내용 |
|---|---|
| `text_check/deberta_baseline.py` | DeBERTa 학습·평가 |
| `text_check/metrics_deberta.csv`, `text_check/thresholds_deberta.json` | 지표와 임계값 |
| `text_check/preds_deberta.csv` | cross_test 문항별 글 판정 (item_id, pred, score) |
| `text_check/gemini_check.py` | Gemini 판정 (검색 사용/미사용), 정답 사이트 걸러내기, 이어 하기 |
| `text_check/wiki_rag.py` | 무료 RAG (위키백과 + Llama), `--split validation`으로 설정 비교 |
| `text_check/raw_llama8b_*_validation.jsonl`, `metrics_llama8b_*_validation.csv` | validation 300개 판정·근거·지표 |
| `text_check/scores_deberta.csv` | DeBERTa 글마다 점수 (validation + test) |
| `text_check/raw_gemini_<search\|nosearch>_<모델>.jsonl` | 글마다 판정·이유·참고한 사이트 |

재현 (저장소 맨 위 폴더에서):

```bash
python results/yumin/text_check/deberta_baseline.py
python results/yumin/text_check/gemini_check.py            # 검색 없이
python results/yumin/text_check/gemini_check.py --search   # 검색 사용 (유료 등급 필요)
python results/yumin/text_check/gemini_check.py --report   # 지금까지 결과 채점
```

RAG 재현 (validation 300개, GPU 1):

```bash
python results/yumin/text_check/wiki_rag.py --split validation --no-retrieval          # Llama 혼자
python results/yumin/text_check/wiki_rag.py --split validation                         # Llama + 위키백과
python results/yumin/text_check/wiki_rag.py --split validation --retriever guardian    # Llama + Guardian
# Qwen3 (별도 가상환경, USE_TF=0), 같은 검색어 재사용
python results/yumin/text_check/wiki_rag.py --split validation --model Qwen/Qwen3-14B --retriever guardian \
    --reuse-queries results/yumin/text_check/raw_llama8b_guardian_validation.jsonl
```
