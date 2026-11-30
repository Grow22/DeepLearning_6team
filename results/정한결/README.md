# 정한결 · 이미지와 글을 함께 활용한 가짜뉴스 탐지

평가 입력 5,003행에 이미지 생성 탐지, 텍스트 사실검증, 사진과 글의 일치 판정을 적용했습니다. 전체 정확도는 **51.71% (2,587 / 5,003)**입니다.

| 파일 | 내용 |
|---|---|
| `report.html` | 브라우저에서 열 수 있는 보고서 |
| `report.rtf` | Word에서 열 수 있는 보고서 |
| `end_to_end_test.csv` | 최종 평가 입력과 정답 |
| `sdxl_team_predictions.csv` | 단계별 예측과 최종 예측 |
| `reviewed_pairs.csv` | 별도로 추가한 불일치 사례 3건의 근거 |

입력은 MiRAGeNews 기반의 교차 시험 5,000행과 전공 프로젝트용으로 확인한 실제 사진·사실인 글 불일치 3행입니다. 1단계는 Organika SDXL Detector를, 3단계는 BLIP과 mDeBERTa를 추가 학습 없이 사용했습니다. 2단계에는 [장성준 팀원 결과](../%EC%9E%A5%EC%84%B1%EC%A4%80/factcheck_scores.csv)의 Claude Haiku 5.5와 웹 검색 판정을 연결했습니다.

CSV의 이미지 경로는 저장소 루트 기준입니다. 루트에서 `python data_preparation/prepare_all.py --test-only`를 실행하면 해당 경로에 사진이 준비됩니다. 이미지 원본은 팀 저장소 기준에 따라 포함하지 않았습니다.
