# 모델 최적화 비교 실험 실행 안내

현재 상태: 평가 코드 구현 및 모의 응답을 이용한 제어 흐름 검증 완료. 실제 모델의 53문항 × 3구조 × 3회 성능 측정은 아직 실행하지 않았다.

## 실행

```bash
cd ~/AI\ Agent
source aicoprof_env/bin/activate
python src/experiments/model_eval_langsmith.py \
  --dataset src/experiments/eval_dataset_ai_tutor_core_53.json \
  --structures single32b multi_slm multi_slm_fallback \
  --repeat 3 \
  --fallback-threshold 0.7 \
  --output-dir outputs/model_eval_fallback
```

총 477개 문항 실행에 router·task 생성·judge 호출이 포함된다. `--no-judge`로 judge를 생략할 수 있으며 이 경우 품질 지표는 null이다. 기본 repeat는 3이고 1 이상 정수를 허용한다. 기존 `--architectures` 옵션도 `--structures`의 별칭으로 지원한다.

## fallback

`multi_slm_fallback`은 7B router confidence가 threshold보다 작으면 32B로 한 번 재분류한다. 같은 값이면 fallback하지 않는다. 잘못된 intent 출력은 confidence 0으로 취급한다. 이후 RAG·일반 답변은 14B, 퀴즈는 32B를 사용한다. confidence는 모델 자체 보고값이다.

## 산출물

- `model_eval_results.json`: 문항별 결과, run_id 및 router/fallback 정보
- `model_eval_results.csv`: 동일 결과의 표 형식
- `model_eval_summary.md`: 구조별 비교표, 문항 분포 통계, 해석 조건 및 실행 명령어
- `model_eval_statistics.json`: 구조별 전체 분포, 각 회차별 통계, 회차 평균 간 평균·표준편차

각 완료 문항마다 저장하므로 중단되면 완료된 결과가 남는다. 재실행은 기존 파일을 덮어쓰며 자동 이어하기는 지원하지 않는다. 중간 산출물을 최종 결과로 사용하기 전에 각 구조에 53×3=159개 행이 있는지 확인한다.

표준편차는 표본 표준편차(ddof=1)이다. 단일 표본에서는 null/N/A로 표기한다. 논문용 표는 회차별 평균의 평균 ± 표준편차를 표시하며 전체 문항의 분포도 별도로 제공한다. 오류 실행 수와 지표별 유효 n을 함께 확인해야 한다.

## 검증 범위

모의 응답으로 threshold 미만·동일·초과 경계, 3구조×3회 반복, 최종 router 기록, no-judge의 null 처리, JSON/CSV 저장 및 표본 표준편차를 확인했다. 모의 결과는 임시 폴더에서 검증하고 실제 성능 결과로 저장하지 않았다. 원격 LangSmith trace 업로드는 확인하지 않았다.

운영 Agent 파일은 변경하지 않았다. 이 비교 평가에서 채점·학습 추천·프로필 의도는 기존 평가기의 general 모델 경로를 유지한다. UI와 실제 학습자 DB를 포함한 종단 간 성능으로 해석하지 않는다.
