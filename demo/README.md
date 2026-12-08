# 시연용 뉴스 진위 판별기

사진과 캡션(사진 설명 글)을 넣으면 팀의 3단계 파이프라인으로 판정해요.
1단계(AI 생성 이미지 탐지)와 2단계(텍스트 사실 검증)를 동시에 돌리고, 둘 다 통과한 뉴스만 3단계(이미지–텍스트 정합성)로 보내요.
하나라도 걸리면 최종 FALSE예요.

화면 하나에 뉴스, 단계별 판정(점수와 임계값), 최종 판정, 정답, Baseline(Qwen) 답이 함께 나와요.
짧은 시연에서 한눈에 보이도록 같은 정보는 한 번만 보여요 (입력 패치는 사진 위 노란 상자, 근거 링크는 1개).
**성능 비교** 탭에는 같은 시험 6,250문항에서 Baseline과 비교한 그림 2개(전체 지표, 뉴스 종류별 정확도)와
논문식 표 2개(항상 FALSE라고 답했을 때 / Baseline / Exp 5, 더 좋은 값은 굵게)가 있어요.

기본 모델은 **Exp 5**예요 (CommFor 384가 사진에서 텍스처가 가장 풍부한 패치를 봄 + Claude Haiku 5.5 웹 검색 + CLIP ViT-L/14).
Exp 4(중앙 패치)는 `--profile exp4`로 켤 수 있어요. 다른 모델은 [모델 바꾸기](#모델-바꾸기)를 보세요.

## 처음 한 번 준비

1. **Python 3.10 이상**과 이 저장소가 있어야 해요. GPU나 torch는 필요 없어요.
2. 패키지 설치 (저장소 맨 위 폴더에서):
   ```bash
   pip install -r demo/requirements.txt
   ```
3. **예시 묶음** 넣기: 받은 `demo_materials.zip`을 저장소 폴더에서 풀어 `data/demo/exp5/` 아래에 `examples.json`과 `images/`가 오게 해요
   (시연용 사진·캡션은 `data/시연용/`에 함께 풀려요).
   사진·글은 라이선스 표시가 없어 깃에 올리지 않고 따로 전해요. 직접 만들려면 [예시 묶음 만들기](#예시-묶음-만들기)를 보세요.
4. **시연 전날 미리 한 번 켜 보기**: 처음 켤 때 모델(약 1.8GB: CLIP 1.7GB, CommFor 84MB)을 받아요.
   한 번 받으면 다음부터는 인터넷 없이도 모델이 바로 떠요.

## 켜기

```bash
python demo/app.py --key-file C:\경로\key.txt      # API 키가 든 텍스트 파일
python demo/app.py                                 # 또는 환경변수 ANTHROPIC_API_KEY
```

Windows에서는 `demo\run_demo.bat C:\경로\key.txt`, 맥에서는 `bash demo/run_demo_mac.sh ~/경로/key.txt`를 실행해도 돼요
(발표용 맥북 준비·시연 순서는 [presentation/README.md](../presentation/README.md)). 저장소 안에 전용 Python 환경(`.venv`)을 만들어
패키지를 거기에만 설치하니, 평소 쓰는 Python은 바뀌지 않아요.
브라우저가 자동으로 열려요 (http://127.0.0.1:8765). 끄려면 터미널에서 Ctrl+C.

- API 키는 2단계(웹 검색으로 텍스트 사실 검증)를 **새로 돌릴 때만** 써요. 한 번에 몇 센트예요.
- 키가 없거나 인터넷이 끊겨도 **예시는 그대로 보여요** (평가 때 결과를 저장해 둔 것).
  직접 넣은 뉴스는 2단계가 "확인 불가"가 되고 최종 판정은 "보류"가 돼요.
- 오른쪽 위 상태 표시는 문제가 있을 때만 보여요: 노랑 = 모델 준비 중(처음 켠 직후 1분쯤) 또는 API 키 없음,
  빨강 = 모델 오류·서버 연결 안 됨. 아무것도 안 보이면 실시간 분석을 할 수 있는 상태예요.
- 화면 크기: 폭 900 이상(1024×768 프로젝터 포함)이면 좌우 2단 한 화면에 다 들어가요. 더 좁으면(노트북 배율이 큰 채로
  프로젝터에 연결한 경우 등) 위아래로 쌓이는데, `Ctrl`+`-`로 한두 번 줄이면 2단으로 돌아와요. 시연 때는 F11(전체 화면)을 추천해요.

## 시연 순서 (예시 6개, 왼쪽 위 사진 줄)

| # | 예시 | 보여 줄 것 |
|---|---|---|
| 1 | 실제 뉴스 (NYT, 갈리아노 전 디올 디자이너 재판 출석) | 세 단계 모두 통과 → TRUE. **Baseline은 FALSE로 틀림** |
| 2 | 맥락 불일치 (같은 갈리아노 사진 + 카터 전 대통령 평양 도착 글) | 사진도 진짜, 글도 사실인데 **3단계가 불일치로 잡음** |
| 3 | AI 이미지 (화산 항공사진) | 1단계가 AI 생성 이미지로 잡음. **Baseline은 TRUE로 속음** |
| 4 | 거짓 텍스트 (나달이 US오픈 결승에서 졌다는 글) | 2단계가 웹 검색 근거로 반박. 글에 빨간 물결 밑줄 |
| 5 | 둘 다 가짜 (AI 테니스 사진 + 거짓 글) | 1·2단계가 모두 잡음 |
| 6 | 실제 뉴스 (BBC, 스코틀랜드 주장) | 다른 언론사 사진도 통과. Baseline은 틀림 |

예시를 누르면 평가 때 낸 결과를 그대로 다시 그려요 (뉴스 아래 `평가 기록`).
그다음 **직접 넣기**(+)로 즉석 사진·글을 넣거나, 예시에서 **실시간 분석**을 눌러 실제로 도는 모습을 보여 줘요
(`실시간`, 1단계 1초, 2단계 5~10초, 3단계 2초 안팎). 마지막으로 **성능 비교** 탭을 보여 줘요.

- 1단계는 사진에서 텍스처가 가장 풍부한 256×256 패치만 봐요 (사진 위 노란 상자 '입력 패치'). 가운데 60% 안에서 고르고, 줄이지 않고 잘라
  파일 형식·크기 차이로 맞히는 꼼수를 막아요. 가운데가 바닥·하늘처럼 밋밋하면 진짜 사진도 AI로 보는 일이 잦아서 바꿨어요(Exp 4 → 5).
- 2단계의 한국어 이유는 화면용 번역이에요 (판정은 영어 원문 기준). 평소엔 2줄만 보이고, 이유 문장을 누르면 전체 문장·영어 원문·근거 제목이
  그 자리 위에 펼쳐져요 (다른 칸은 움직이지 않음). 다시 누르거나 바깥을 누르거나 Esc를 누르면 닫혀요.
- 직접 넣은 캡션이 한국어(라틴 문자가 아닌 글)면 3단계는 Claude로 영어로 번역한 캡션으로 CLIP 유사도를 재요
  (CLIP은 영어로 배운 모델이라 한국어 그대로는 맞는 짝도 유사도가 낮게 나와요). 3단계 판정에 마우스를 올리면
  번역한 캡션이 보여요. 번역하지 못하면 '불일치'로 잘못 걸지 않고 '확인 불가'(보류)로 둬요.
- 직접 넣기 칸에는 사진 파일과 글 파일(.txt)을 함께 끌어다 놓을 수 있어요. 어디에 놓아도 사진은 사진 칸, 글은 캡션 칸으로 가요
  (캡션은 덮어쓰기, 메모장 UTF-8·ANSI 저장 모두 읽음). 칸 밖에 떨어뜨려도 브라우저가 파일을 새 탭으로 열지 않아요.
- 너무 작은(32px 미만)·길쭉한(20:1 넘음)·큰(5,000만 화소 넘음) 사진은 넣기 전에 짧은 문구로 돌려보내요.

## 평가와 같은지 확인한 것 (tests/)

| 확인 | 결과 |
|---|---|
| 1단계 CommFor 점수 | 공식 코드(Colab GPU)로 낸 평가 점수와 같음 (12장, 로짓 차이 0.00003 안쪽. 점수가 1에 아주 가까운 1장만 0.004) |
| 1단계 정규화 | 팀 데이터 준비 코드(prepare_ai_photos.py)와 픽셀까지 같음 |
| 1단계 패치 자리 (Exp 5) | 실제 시험 사진 12장에서 실험 코드(commfor_texture.py)와 고른 자리·점수가 같음. 예시도 같지 않으면 묶음을 만들지 않음 |
| 2단계 지시문·모델·검색 횟수 | 평가 코드(factcheck.py)와 글자 하나까지 같음 |
| 3단계 CLIP 유사도 | 통일 평가 때 기록한 값과 0.01 안쪽 (10문항) |
| 예시 6개의 최종 판정 | 평가(unified_predictions.csv)와 같지 않으면 예시 묶음을 만들지 않음 |

```bash
pip install pytest httpx
python -m pytest demo/tests -q        # 실제 사진이 필요한 테스트는 data/ai_photos가 있을 때만 돌아요
```

## 모델 바꾸기

판정 틀(1·2단계 → 3단계)은 고정이고, 단계마다 어떤 모델과 임계값을 쓸지는 `demo/profiles/<이름>.json`에 적어요.

1. 같은 모듈에 임계값만 다르면: `profiles/exp5.json`을 복사해 임계값과 지표를 고치고 `--profile 새이름`으로 켜요.
   1단계 패치는 `photo.crop`으로 정해요 (`center` 중앙, `texture` 텍스처가 가장 풍부한 곳).
2. 다른 모델이면: `engine/pipeline.py`의 `MODULES`에 모듈 클래스를 하나 등록해요.
   `run(image, caption)`이 `{"status": "pass" | "flag" | "error", "score", "threshold", "detail"}`을 돌려주면 돼요.
3. 임계값은 반드시 validation에서 고른 값을 쓰고, 프로필의 `metrics`에는 통일 평가 세트 테스트 결과를 적어요.
4. 예시 묶음을 그 모델로 다시 만들어요: `python demo/prepare_examples.py --live --profile 새이름 --baseline …`

## 예시 묶음 만들기

예시 문항 번호는 `demo/examples.json`에 있어요. 예시는 평가 때 결과로 다시 세워요 (발표 수치와 똑같은 결과).
예시는 Exp 5가 맞힌 문항 가운데 Baseline이 틀린 것을 섞어 골랐어요. 전체 성적은 **성능 비교** 탭의 수치예요.

```bash
python demo/prepare_examples.py --profile exp5 \
  --predictions reports/data/unified_predictions.csv \
  --commfor results/장성준/commfor384_texture_scores.csv \
  --factcheck data/factcheck/claude-haiku-5-5-test.jsonl \
  --baseline reports/qwen3-vl-fp16-baseline/predictions.csv \
  --translate
```

`--translate`는 화면에 보여 줄 한국어(캡션·이유 번역)를 만들어요 (API 키 필요, 1센트 안팎).
다른 묶음에 이미 번역이 있으면 대신 `--korean-from 그_묶음/examples.json`으로 가져와요.

평가 결과 파일은 `univfd-claude-experiment`·`qwen-mirage-experiment` 브랜치와 로컬 `data/`에 있어요.

## 파일

| 파일 | 내용 |
|---|---|
| `app.py` | 시연 서버 (FastAPI). 화면, 예시, 판별 결과를 단계별로 흘려보냄 |
| `engine/photo.py` | 1단계 CommFor 384 (numpy로 계산, torch 없음), 패치 고르기 (중앙·텍스처가 가장 풍부한 곳) |
| `engine/text.py` | 2단계 Claude 웹 검색 텍스트 사실 검증, 화면용 한국어 번역, 3단계용 영어 번역 |
| `engine/context.py` | 3단계 CLIP 유사도 (onnxruntime) |
| `engine/pipeline.py` | 판정 흐름, 모듈 등록, 프로필 읽기 |
| `profiles/` | 모델·임계값·지표 (exp5 기본, exp4, baseline) |
| `static/` | 화면 (HTML·CSS·JS, 글꼴 Wanted Sans·Newsreader: SIL OFL) |
| `prepare_examples.py` | 예시 묶음 만들기 |

모델 가중치: CommFor 384 (OwensLab, MIT), CLIP ViT-L/14 (OpenAI, Xenova ONNX 변환, MIT). 처음 켤 때 Hugging Face에서 받아요.
