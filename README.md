# AI Tutor Agent

수업자료 기반 검색, 퀴즈, 학습 기록과 개인화 복습을 하나의 에이전트 흐름으로 연결한 로컬 AI 튜터입니다.

## 프로젝트 목적

대학생이 여러 형식의 수업자료를 더 쉽게 탐색하고, 학습 내용을 퀴즈로 확인하며, 누적 학습 기록을 바탕으로 취약 주제와 복습 순서를 추천받도록 지원합니다. Streamlit UI, Ollama 기반 로컬 LLM, LangChain Tool, ChromaDB 검색을 결합했으며 단일 대형 모델과 역할별 소형 모델 구조의 속도·품질 trade-off도 평가할 수 있습니다.

## 핵심 기능

- Intent 분석 및 AI Orchestrator 기반 요청 처리
- 의도에 따른 Tool Routing
- 수업자료 Vector DB 구축과 RAG 질의응답
- 객관식 퀴즈 생성 및 자동 채점
- 학번 기반 사용자 학습 기록 저장
- 취약 주제 분석, 복습 추천과 복습 퀴즈 생성
- PDF, DOCX, PPTX, XLSX 파일 업로드 분석
- 최근 대화 저장 및 복원
- Streamlit 기반 대화형 UI

## 전체 동작 구조

```text
사용자 입력
  → AI Orchestrator
  → Intent 분석
  → Tool 선택
  → RAG / Quiz / Grading / Recommendation
  → LLM 응답 생성
  → 사용자 DB 저장
```

주요 진입점은 `src/app.py`이며, `src/orchestrator/ai_orchestrator.py`가 의도 분류와 Tool 실행을 조정합니다.

## 사용 모델

Ollama에서 다음 Qwen2.5 모델을 사용합니다.

- `qwen2.5:32b`
- `qwen2.5:14b`
- `qwen2.5:7b`

모델 최적화 평가에서는 세 구조를 비교합니다.

1. `single32b`: router와 모든 생성 작업에 32B 사용
2. `multi_slm`: router 7B, RAG·일반 답변 14B, 퀴즈 32B
3. `multi_slm_fallback`: 7B router의 confidence가 threshold보다 낮으면 32B로 재분류

## 평가 지표

- Accuracy, Macro Precision, Macro Recall, Macro F1
- intent별 Precision, Recall, F1과 Confusion Matrix
- Router, Fallback, Retrieval, Generation, Total Latency
- Fallback Rate
- Answer Relevance, RAG Faithfulness, Quiz Quality

반복 실험은 회차별 결과와 평균 ± 표본 표준편차(`ddof=1`)를 생성합니다.

## 현재 검증 상태

- Agent 자동 기능 검증: PASS 13 / 13
- Streamlit UI 수동 검증 완료
- 모델 구조 Smoke Test 완료
- 3개 모델 구조 비교 평가 파이프라인 구현 완료
- `core53` 53문항 단일 실행 완료, 반복 실험(`--repeat 3`)은 미진행

이는 개발 환경의 기능 검증 결과이며 실제 학습 효과나 모든 배포 환경의 정상 동작을 보장하는 수치는 아닙니다.

### 53문항 단일 실행 결과

| 구조 | Intent 정확도 | 평균 latency | 답변 관련성 | RAG 근거성 | 퀴즈 품질 |
|---|---|---|---|---|---|
| 단일 32B | 100.00% | 16.003초 | 4.736/5 | 0.678/1 | 4.1/5 |
| 역할별 모델 | 92.45% | 8.437초 | 4.472/5 | 0.515/1 | 3.0/5 |

역할별 모델 구조는 평균 지연시간이 약 47.3% 줄었지만 의도 정확도, 답변 관련성, RAG 근거성, 퀴즈 품질은 모두 낮아졌습니다.

한 번만 실행한 결과이며, 답변 관련성·RAG 근거성·퀴즈 품질은 LLM(Qwen2.5 32B)이 채점했습니다. 구조 간 차이를 확정하려면 반복 실험이 필요합니다. 자세한 내용은 [프로젝트 기술 정리](AI_Tutor_Project_Technical_Summary.md) 6.4절에 있습니다.

## 개발 환경

- Python 3.13.12
- Streamlit 1.57.0
- LangChain / LangGraph
- Ollama
- ChromaDB
- scikit-learn
- LangSmith

세부 패키지 버전은 [`requirements.txt`](requirements.txt)를 확인하세요. SLM 파인튜닝은 별도 의존성 파일 `src/slm_finetune/requirements_slm.txt`을 사용합니다.

## 설치

### 1. 저장소와 가상환경 준비

```bash
cd ~/AI\ Tutor\ Agent
python3.13 -m venv aicoprof_env
source aicoprof_env/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
```

LangSmith 연동을 사용할 때만 `.env`에 개인 API Key를 입력합니다. `.env`는 Git 추적 대상이 아닙니다.

### 3. Ollama 모델 준비

별도 터미널에서 서버를 실행합니다.

```bash
ollama serve
```

필요한 모델을 내려받습니다.

```bash
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
ollama pull qwen2.5:32b
```

### 4. 수업자료와 Vector DB 준비

저작권과 용량 문제로 수업자료 원본과 생성된 ChromaDB는 저장소에 포함하지 않습니다. 사용 권한이 있는 `.pdf`, `.pptx`, `.ipynb` 자료를 로컬 `data/`에 배치한 뒤 실행합니다.

```bash
python src/build_vectordb.py
```

주의: 이 스크립트는 기존 로컬 `chroma_db/`를 초기화한 뒤 다시 생성합니다.

## 실행

```bash
source aicoprof_env/bin/activate
python -m streamlit run src/app.py \
  --server.port 8501 \
  --server.fileWatcherType none
```

## 기능 점검

기능 점검은 테스트 학번의 로컬 DB에 기록을 추가할 수 있습니다.

```bash
python src/experiments/agent_health_check.py
```

## 모델 평가

가벼운 Smoke Test:

```bash
python src/experiments/model_eval_langsmith.py \
  --dataset src/experiments/eval_dataset_smoke_6.json \
  --structures single32b multi_slm multi_slm_fallback \
  --repeat 1 \
  --fallback-threshold 0.7 \
  --warmup-requests 1 \
  --no-judge \
  --output-dir outputs/model_eval_fallback_smoke
```

Fallback threshold 점검:

```bash
python src/experiments/model_eval_langsmith.py \
  --dataset src/experiments/eval_dataset_fallback_smoke.json \
  --structures multi_slm_fallback \
  --repeat 1 \
  --fallback-thresholds 0.5 0.6 0.7 0.8 0.9 \
  --warmup-requests 1 \
  --no-judge \
  --output-dir outputs/model_eval_threshold_sweep
```

본 실험은 `eval_dataset_ai_tutor_core_53.json`, `--repeat 3`을 사용합니다. 긴 실행 시간과 GPU 자원을 요구하므로 Smoke Test 이후 진행하는 것을 권장합니다.

## 프로젝트 구조

```text
AI Tutor Agent/
├── README.md
├── requirements.txt
├── .env.example
├── docs/
│   └── PUBLICATION_AUDIT.md
├── src/
│   ├── app.py                       # Streamlit UI
│   ├── config.py                    # 모델·경로 설정
│   ├── build_vectordb.py            # 수업자료 Vector DB 구축
│   ├── orchestrator/
│   │   └── ai_orchestrator.py       # Intent 분석과 Tool orchestration
│   ├── tools/
│   │   ├── search_tools.py          # ChromaDB 검색
│   │   ├── quiz_tools.py            # 퀴즈 생성·채점
│   │   └── user_profile_tools.py    # 사용자 통계 Tool
│   ├── utils/
│   │   ├── user_manager.py          # 사용자 DB와 학습 기록
│   │   ├── concept_mapper.py        # 개념 관계·학습 추천
│   │   └── concept_map.json
│   ├── experiments/                 # 기능·모델 평가 코드와 데이터셋
│   └── slm_finetune/                # 독립적인 Intent SLM 실험
├── data/                            # 로컬 수업자료, Git 제외
├── chroma_db/                       # 생성된 Vector DB, Git 제외
└── outputs/                         # 생성된 실험 결과, README 외 Git 제외
```

## 문서

- [프로젝트 기술 정리](AI_Tutor_Project_Technical_Summary.md)
- [Streamlit UI 검증 체크리스트](AI_Tutor_Agent_UI_검증_체크리스트.md)
- [GitHub 공개 점검 보고서](docs/PUBLICATION_AUDIT.md)
- [모델 평가 실행 안내](outputs/model_eval_fallback/README.md)
- [Intent SLM 파인튜닝 안내](src/slm_finetune/README.md)

자동 점검 결과와 모델 출력 원본은 `outputs/` 아래에 생성되며 기본적으로 Git에서 제외됩니다.

## 향후 연구 방향

- `single32b`, `multi_slm`, `multi_slm_fallback`의 속도·품질 trade-off 분석
- fallback threshold sweep을 통한 정확도와 비용 최적점 탐색
- 3회 이상 반복 실험과 통계적 변동성 분석
- router, retrieval, generation 단계별 병목 분석
- 학습자 수준별 난이도 적응과 장기 학습 효과 평가

## 공개 전 주의사항

`.env`, 사용자 DB, 대화 기록, 수업자료, ChromaDB, 모델 adapter/checkpoint와 원시 평가 결과는 공개 저장소에 올리지 마세요. 수업자료는 파일 크기뿐 아니라 저작권과 배포 권한도 별도로 확인해야 합니다.

