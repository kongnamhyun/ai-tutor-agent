# GitHub 공개 준비 점검 보고서

점검 대상: `/home/a202192019/AI Tutor Agent`  
점검일: 2026-09-14

이 문서는 파일을 삭제하지 않고 공개 가능 항목, 비공개 항목과 정리 후보를 구분한 보고서다.

## 주요 구조와 역할

| 경로 | 역할 | 공개 권장 여부 |
|---|---|---|
| `src/app.py` | Streamlit 로그인·채팅·업로드 UI | 공개 가능 |
| `src/orchestrator/ai_orchestrator.py` | intent 분석, 상태 관리, Tool routing | 공개 가능 |
| `src/tools/` | 검색, 퀴즈, 사용자 통계 Tool | 공개 가능 |
| `src/utils/` | 사용자 기록과 개념 기반 추천 | 코드·`concept_map.json` 공개 가능 |
| `src/build_vectordb.py` | 로컬 수업자료 Vector DB 생성 | 공개 가능 |
| `src/experiments/` | Agent 점검과 모델 구조 평가 | 코드·평가 데이터셋 공개 가능 |
| `src/slm_finetune/` | Intent SLM 파인튜닝 독립 실험 | 코드·문서·학습 JSONL 공개 가능 |
| `data/` | 수업자료 원본 | 비공개 권장 |
| `chroma_db/` | 생성된 임베딩 인덱스 | 비공개 |
| `outputs/` | 자동 생성 평가 결과 | 실행 안내 README 외 기본 비공개 |
| `aicoprof_env/` | 로컬 Python 가상환경 | 비공개 |

## 문서 위치와 용도

| 문서 | 용도 | 처리 |
|---|---|---|
| `AI_Tutor_Project_Technical_Summary.md` | 졸업논문용 전체 기술 정리 | 루트에서 유지·공개 가능 |
| `AI_Tutor_Agent_UI_검증_체크리스트.md` | Streamlit 수동 검증 기록 | 루트에서 유지·공개 가능 |
| `outputs/model_eval_fallback/README.md` | 모델 평가 실행 가이드 | `.gitignore` 예외로 공개 가능 |
| `outputs/agent_health_check/agent_health_check_report.md` | 특정 환경의 자동 점검 결과 | 로컬 산출물로 유지, 기본 비공개 |
| `MODIFICATIONS_SUMMARY.md` | 과거 수정 내역 | 공개 가능하나 `docs/archive/` 이동 후보 |
| `src/slm_finetune/README.md` | Intent SLM 실험 안내 | 공개 가능 |

## 실험 파일 분류

### 유지할 실행 코드

- `model_eval_langsmith.py`: 세 모델 구조, 반복, warm-up, 단계별 latency와 threshold sweep 평가
- `agent_health_check.py`: 운영 Agent 비-UI 기능 자동 점검
- `make_eval_dataset.py`: 평가 데이터셋 생성 보조 스크립트

### 본 실험용 데이터

- `eval_dataset_ai_tutor_core_53.json`: 3개 구조 핵심 비교용 53문항
- `eval_dataset_ai_tutor_judge_18.json`: LLM judge 품질 평가용 부분 데이터셋

### Smoke Test용 데이터

- `eval_dataset_smoke_6.json`: 세 구조의 빠른 기본 동작 점검. 파일명과 달리 현재 실제 문항 수는 5개
- `eval_dataset_fallback_smoke.json`: 모호한 표현과 fallback threshold 경계 점검

### 임시 생성 파일

- `model_eval_langsmith.py.orig`: 패치 과정의 백업으로 보이며 실행에는 사용되지 않음
- `src/experiments/__pycache__/`: Python 자동 생성 캐시

## GitHub에 올려도 되는 항목

- 루트 `README.md`, `.gitignore`, `.env.example`, `requirements.txt`
- `src/`의 Python 소스와 패키지 초기화 파일
- `src/utils/concept_map.json`
- `src/experiments/`의 평가 코드와 네 평가 JSON 데이터셋
- `src/slm_finetune/`의 README, requirements, scripts와 직접 작성·생성한 학습 JSONL
- 루트 기술 문서와 UI 체크리스트
- `docs/` 문서
- `outputs/**/README.md` 실행 가이드

공개 전 평가 데이터와 학습 JSONL에 개인정보나 외부 저작물의 장문 인용이 없는지 최종 육안 검토하는 것을 권장한다.

## GitHub에 올리면 안 되는 항목

- `.env`: 비어 있지 않은 `LANGSMITH_API_KEY`가 존재함
- `aicoprof_env/`: 약 8.8GB의 로컬 가상환경
- `chroma_db/`: 약 318MB의 생성 인덱스
- `data/`: 약 1.4GB의 수업자료이며 저작권·배포 권한 확인 필요
- `*.db`, `*.sqlite*`: 사용자 기록과 생성 DB
- `src/data/chat_sessions/`: 학번이 포함된 실제 대화 기록
- `src/slm_finetune/adapters/`: LoRA adapter와 tokenizer 산출물
- `src/slm_finetune/outputs/training_logs/`: checkpoint, optimizer와 학습 상태
- `outputs/`의 CSV·JSON·자동 생성 Markdown 결과
- 로컬 Ollama 데이터, Hugging Face 캐시와 모델 가중치

## 삭제하지 않은 정리 후보

| 후보 | 이유 | 권장 조치 |
|---|---|---|
| `src/experiments/model_eval_langsmith.py.orig` | 현재 평가 코드의 중복 백업 | 최신 코드 확인 후 삭제 |
| `eval_dataset_smoke_6.json` 파일명 | 실제 데이터는 5문항이라 이름과 불일치 | 문항 추가 또는 파일명 변경 검토 |
| 루트·`src/`·`src/orchestrator/`의 여러 `user_data.db` | 위치가 중복되고 실제 사용 DB 혼동 가능 | `src/config.py` 기준 실제 DB만 로컬 유지 |
| 루트와 `src/orchestrator/`의 여러 Chroma 경로 | 생성 인덱스 위치 혼동 가능 | `src/config.py`의 루트 `chroma_db/`만 표준화 검토 |
| `src/reset_db.py` | 0바이트 파일 | 참조 여부 확인 후 삭제 또는 구현 |
| 여러 `outputs/model_eval*` 디렉터리 | 과거·중간 실험 산출물 중복 | 논문 채택 결과만 별도 보관 후 로컬 정리 |
| `src/slm_finetune/outputs/training_logs/checkpoint-36/` | 재생성 가능한 대용량 checkpoint | 외부 모델 저장소 또는 로컬 아카이브로 이동 |
| `src/slm_finetune/adapters/qwen2_5_3b_intent_lora/` | 약 26MB의 모델 산출물 | Git LFS/모델 저장소 사용 또는 release에서 별도 배포 |
| `MODIFICATIONS_SUMMARY.md` | 루트 문서 성격 중복 | `docs/archive/` 이동 후보 |
| 모든 `__pycache__/`, `*.pyc` | 자동 생성 파일 | 필요 시 로컬 삭제 가능, Git에서는 무시됨 |

이번 정리에서는 위 파일을 삭제하거나 이동하지 않았다.

## 보안 점검 결과

- `.env`에 실제 값이 설정된 `LANGSMITH_API_KEY`가 확인됐다. 값은 출력하지 않았으며 `.gitignore`로 차단했다.
- 공개 대상 Python 코드에서 API Key, 비밀번호 또는 Hugging Face token의 하드코딩은 발견되지 않았다.
- `token` 문자열은 LLM token 제한 설정과 tokenizer 관련 표현에서 발견됐으며 비밀값으로 판단되지 않는다.
- adapter/checkpoint의 tokenizer JSON에서도 `token`, `password`, `api_key` 어휘가 검색되지만 tokenizer vocabulary에 의한 오탐이다. 해당 디렉터리는 모델 산출물로서 전체 무시한다.
- DB와 대화 기록은 내용과 관계없이 공개 대상에서 제외한다.

## 공개 전 추가 확인

- 공개 라이선스가 아직 없다. 저작권 정책을 정한 뒤 `LICENSE` 추가를 권장한다.
- `git init` 전에 `git check-ignore -v`를 사용할 수 없으므로, 저장소 초기화 후 첫 `git add` 전에 `git status --ignored`와 staged 파일을 반드시 검토한다.
- 수업자료나 모델 파일이 이미 다른 Git 저장소 이력에 들어간 적이 있다면 `.gitignore`만으로 제거되지 않으므로 이력 정리가 별도로 필요하다.
