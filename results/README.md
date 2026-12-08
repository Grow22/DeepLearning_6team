# 팀원별 실험 결과

팀원마다 각자 고른 방법으로 같은 데이터를 판정한 결과예요. 자세한 내용은 각 폴더의 README에 있어요.

| 팀원 | 방법 | 결과 |
|---|---|---|
| 장성준 | UnivFD 사진 판정 · Claude 웹 검색 텍스트 판정 · CLIP 짝 판정, 카드 편집 실험 | [장성준/](장성준/) · 최종 파이프라인 Exp 1–6은 [`univfd-claude-experiment` 브랜치](https://github.com/Grow22/DeepLearning_6team/tree/univfd-claude-experiment) |
| 우유민 | UnivFD·Community Forensics 사진 판정 비교, RAG 텍스트 판정, 정합성 판정, 파이프라인 결합 | [yumin/](yumin/) |
| 정한결 | CoDE 사진 판정 · Exa 웹 검색 캡션 검증 · Jina CLIP v2 정합성 | [정한결/](정한결/) |
| 최영록 | MobileNetV2 사진 판정 · 사진·캡션 짝 판정 | [최영록/](최영록/) |
| 남규민 | Baseline: Qwen3-VL-2B 단독 판정, RAG·GenD 결합 비교 | [`qwen-mirage-experiment` 브랜치](https://github.com/Grow22/DeepLearning_6team/tree/qwen-mirage-experiment) |

## 올리는 방법

각자 `results/<이름>/` 폴더를 만들어 자유롭게 올려요. (사진은 올리지 않아요)

결과를 비교할 수 있게 이 세 가지는 같이 적어 주세요.
- 테스트 데이터로 낸 결과인지
- 정확도 (split별)
- 웹 검색을 썼는지
