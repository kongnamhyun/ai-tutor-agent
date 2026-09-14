# AI Tutor 프로젝트 기술 정리 보고서

> 작성 기준: `/home/a202192019/AI Agent`의 현재 소스 코드와 저장 산출물  
> 작성 목적: 졸업논문의 시스템 설계, 구현, 실험 및 한계 분석 자료로 활용  
> 주의: 본 문서는 코드에 실제로 구현된 기능과 실험 단계의 기능을 구분하여 기술한다.

## 1. 프로젝트 개요

### 1.1 프로젝트명

**인공지능학과 수업자료 기반 개인화 AI Tutor Agent**

소스 코드와 UI에서는 간단히 **AI Tutor**라는 명칭을 사용한다. 시스템은 단순 질의응답 챗봇이 아니라, 수업자료 검색, 퀴즈 생성·채점, 학습 이력 관리, 취약 주제 분석 및 복습 추천을 하나의 대화형 인터페이스에서 제공하는 학습 지원 에이전트이다.

### 1.2 목적

이 프로젝트의 목적은 인공지능학과 학생이 여러 과목의 강의자료를 일일이 탐색하지 않고도 자연어 질문을 통해 필요한 내용을 찾고, 검색된 수업자료를 근거로 설명을 받으며, 퀴즈를 이용해 이해도를 점검하고, 누적된 결과를 바탕으로 개인화된 복습 방향을 추천받도록 하는 것이다.

세부 목적은 다음과 같다.

- 학번을 개인 식별자로 사용하여 대화 및 퀴즈 기록을 분리한다.
- PDF, PPTX, IPYNB 형태의 강의자료를 벡터 검색이 가능한 지식 저장소로 변환한다.
- 사용자의 의도를 분류하여 검색, 퀴즈, 채점, 학습 추천 등의 기능으로 자동 라우팅한다.
- RAG(Retrieval-Augmented Generation)를 통해 일반 LLM 답변보다 수업자료 근거성이 높은 답변을 제공한다.
- 객관식 퀴즈의 생성과 자동 채점을 수행하고, 결과를 사용자별 데이터베이스에 누적한다.
- 오답률과 개념 간 선후 관계를 활용해 취약 주제 및 복습 순서를 제시한다.
- 단일 대형 모델과 역할별 모델 분리 구조를 비교하여 응답 속도와 품질 간의 절충 관계를 분석한다.

### 1.3 사용 기술

| 구분 | 기술 | 프로젝트 내 역할 |
|---|---|---|
| 프로그래밍 언어 | Python | 전체 애플리케이션, 데이터 처리, 평가 코드 구현 |
| 웹 UI | Streamlit | 로그인, 채팅, 파일 업로드, 통계, 대화 기록 화면 |
| LLM 실행 | Ollama, `langchain-ollama`의 `ChatOllama` | 로컬 Qwen2.5 모델 호출 |
| 주 LLM | `qwen2.5:32b` | 현재 프로덕션 의도 분석, RAG 답변, 일반 답변, 퀴즈 생성 |
| 실험 모델 | `qwen2.5:7b`, `qwen2.5:14b`, `qwen2.5:32b` | 역할별 모델 분리 비교 실험 |
| SLM 파인튜닝 | Hugging Face Transformers, PEFT/LoRA, `Qwen/Qwen2.5-3B-Instruct` | 독립된 의도분류 특화 모델 실험 |
| 에이전트 흐름 | LangGraph | 상태 기반 오케스트레이션 그래프 구성 |
| 도구 추상화 | LangChain Tools, ReAct Agent | 검색 및 퀴즈 도구 정의·호출 |
| Vector DB | Chroma | 수업자료 청크와 임베딩 영구 저장 및 유사도 검색 |
| 임베딩 | `jhgan/ko-sroberta-multitask` | 한국어 문서와 질의를 벡터로 변환 |
| 문서 적재 | LangChain document loaders | PDF, PPTX, IPYNB 수업자료 로드 |
| 문서 분할 | `RecursiveCharacterTextSplitter` | 1,000자 청크, 200자 중첩으로 분할 |
| 사용자 저장소 | SQLite, JSON 보조 모드 | 사용자, 대화, 퀴즈 결과, 취약 주제 저장 |
| 업로드 문서 파싱 | PyMuPDF, pypdf/PyPDF2, python-docx, python-pptx, openpyxl, olefile 등 | UI에서 업로드된 문서의 텍스트 추출 |
| 실험 추적 | LangSmith | 선택적 함수 trace와 평가 데이터셋 업로드 |
| 평가 산출물 | JSON, CSV, Markdown | 문항별 결과와 구조별 요약 저장 |

### 1.4 해결하려는 문제

기존 학습 환경에서는 강의자료가 과목별 PDF, PPTX, 노트북 파일로 흩어져 있어 필요한 내용을 빠르게 찾기 어렵고, 일반 목적 LLM은 실제 수업자료와 다른 내용을 생성할 가능성이 있다. 또한 학생이 퀴즈를 풀어도 결과가 지속적으로 누적되지 않으면 자신의 취약 개념을 객관적으로 파악하기 어렵다.

본 시스템은 이를 다음과 같이 해결한다.

1. 강의자료를 Chroma Vector DB로 통합한다.
2. 사용자의 질문을 의도별로 분류한다.
3. 수업 관련 질문은 자료를 검색한 뒤 검색 문맥을 LLM 프롬프트에 삽입한다.
4. 퀴즈와 채점 요청은 별도의 구조화된 처리 경로로 실행한다.
5. 사용자별 기록을 저장하고 오답률에 따라 취약 주제를 계산한다.
6. 정적 개념 맵의 선행·후속 관계를 이용해 복습 순서를 추천한다.

---

## 2. 전체 폴더 및 파일 구조

### 2.1 주요 구조

현재 저장소에는 소스 코드뿐 아니라 대규모 강의자료, 구축된 벡터 DB, 실행 환경, 실험 결과가 함께 들어 있다. 핵심 구조는 다음과 같다.

```text
AI Agent/
├── AI_Tutor_Project_Technical_Summary.md   # 본 기술 보고서
├── MODIFICATIONS_SUMMARY.md                # 이전 수정·검증 기록
├── .env                                    # 실행 및 LangSmith 관련 환경 설정
├── aicoprof_env/                           # Python 가상환경
├── data/                                   # 원본 수업자료 642개
│   ├── AI알고리즘/
│   ├── Deep Learning/
│   ├── IOT 프로그래밍/
│   ├── 강화학습/
│   ├── 기계학습/
│   ├── 데이터베이스/
│   ├── 리눅스운영체제/
│   ├── 비지도학습/
│   ├── 유전알고리즘/
│   ├── 인공지능 시스템/
│   ├── 인공지능수학심화/
│   ├── 자연어처리/
│   └── 파이썬웹프로그래밍/
├── chroma_db/                              # 운영용 Chroma Vector DB
├── outputs/                                # 모델 비교 평가 결과
│   ├── model_eval/
│   ├── model_eval_core53_judge/
│   ├── model_eval_core53_nojudge/
│   ├── model_eval_core53_routerfix_nojudge/
│   └── model_eval_judge18/
└── src/
    ├── app.py                              # Streamlit 웹 애플리케이션
    ├── config.py                           # 모델·DB·경로 공통 설정
    ├── build_vectordb.py                   # 수업자료 Vector DB 구축
    ├── reset_db.py                         # 사용자 DB 초기화 보조 스크립트
    ├── user_data.db                        # 실제 기본 사용자 SQLite DB
    ├── orchestrator/
    │   ├── ai_orchestrator.py              # LangGraph 기반 핵심 조율 엔진
    │   └── chroma_db/                      # 별도로 남아 있는 Chroma DB 사본
    ├── tools/
    │   ├── search_tools.py                 # RAG 및 메타데이터 검색 Tool
    │   ├── quiz_tools.py                   # 퀴즈 생성·채점
    │   └── user_profile_tools.py           # 프로필 Tool/Sub-Agent 확장 예시
    ├── utils/
    │   ├── user_manager.py                 # SQLite/JSON 사용자 기록 관리
    │   ├── concept_mapper.py               # 개념 관계 조회·학습 순서 추천
    │   └── concept_map.json                # 정적 개념 관계망
    ├── data/chat_sessions/                 # 학번별 최근 대화 세션 JSON
    ├── experiments/
    │   ├── model_eval_langsmith.py         # 단일 32B와 다중 모델 비교 평가
    │   ├── make_eval_dataset.py            # 평가셋 생성 스크립트(현재 53문항 정의)
    │   ├── eval_dataset_ai_tutor_core_53.json
    │   └── eval_dataset_ai_tutor_judge_18.json
    └── slm_finetune/
        ├── README.md
        ├── data/                           # train/valid/test JSONL
        ├── scripts/                        # 데이터 생성, 기준 평가, LoRA 학습·평가
        ├── adapters/                       # 학습된 3B LoRA adapter
        └── outputs/                        # 파인튜닝 전후 비교 결과
```

원본 자료는 현재 642개이며 확장자별로 IPYNB 441개, PDF 191개, PPTX 10개이다. `data/`는 약 1.4GB, 운영용 `chroma_db/`는 약 318MB이다.

### 2.2 지정 파일별 역할

#### `src/app.py`

Streamlit 기반 사용자 인터페이스와 UI 세션 관리의 진입점이다.

- 학번 입력만으로 로그인하고 `AIOrchestrator` 객체를 생성한다.
- 채팅 입력을 `AIOrchestrator.process()`에 전달하고 응답을 렌더링한다.
- 사이드바에서 퀴즈 수, 정확도, 취약 주제를 표시한다.
- 통계 화면과 DB 기반 최근 기록 화면을 제공한다.
- PDF, DOCX, PPTX, HWP/HWPX, XLSX, IPYNB, 코드·텍스트 파일을 파싱한다.
- 한 번에 최대 5개 파일, 파일당 최대 80,000자, 전체 최대 180,000자를 LLM 입력으로 구성한다.
- 최근 채팅 세션과 오케스트레이터 런타임 상태를 학번별 JSON으로 저장·복원한다.

#### `src/orchestrator/ai_orchestrator.py`

시스템의 핵심 제어부이다. `OrchestratorState`를 사용하는 LangGraph 상태 그래프를 만들고, 사용자의 입력을 적절한 기능으로 전달한다.

- 10개 내부 의도(`SEARCH`, `COURSE_SEARCH`, `GENERAL_HELP`, `POLICY_SEARCH`, `QUIZ`, `GRADING`, `LEARNING`, `PROFILE`, `DIAGNOSIS`, `FEEDBACK`)를 정의한다.
- LLM JSON 분류와 규칙 기반 보정 로직을 결합한다.
- 의도에 따라 검색 Tool, 퀴즈 처리 함수, 학습 관련 서브에이전트 함수를 선택한다.
- 직전 퀴즈, 최근 학습 주제, clarification 상태를 유지한다.
- 검색 결과를 문맥으로 전달해 RAG 최종 답변을 생성한다.
- 퀴즈 채점 결과와 대화 기록을 `UserManager`에 저장한다.

#### `src/tools/search_tools.py`

Chroma DB와 연결되는 검색 계층이다.

- 운영용 Chroma DB와 동일한 한국어 임베딩 모델을 초기화한다.
- `data/`의 하위 폴더명을 과목명으로 자동 인식한다.
- 질문에서 공백 차이를 허용해 과목명을 추출한다.
- 전체 수업자료, 특정 과목, 학교 규정, 전체 자료 검색 Tool을 제공한다.
- 문서 내용과 함께 파일명, 페이지, 과목, 유형, 분류, 상대 경로를 문자열로 반환한다.
- 메타데이터 필터 검색이 실패하면 일반 유사도 검색으로 fallback한다.

#### `src/tools/quiz_tools.py`

수업자료 기반 객관식 퀴즈 생성과 결정론적 자동 채점을 담당한다.

- 먼저 `search_course_material`을 호출하여 퀴즈 근거 문맥을 가져온다.
- LLM에게 문제, 보기 4개, 정답, 해설, 출처를 JSON으로 생성하도록 요구한다.
- 한 요청에서 최대 5문제를 생성하며, 이전 생성 문제를 프롬프트에 넣어 중복을 줄인다.
- 사용자에게는 정답을 숨긴 문제만 표시하고, 정답 메타데이터는 런타임 상태에 보관한다.
- `2`, `2번`, `1 3 2`, `1,3,2`, `132` 등 단일·다중 답안을 파싱한다.
- LLM을 다시 호출하지 않고 저장된 정답과 직접 비교하여 채점한다.

#### `src/utils/user_manager.py`

학번을 키로 대화·퀴즈·취약 주제를 영구 저장하는 데이터 계층이다.

- SQLite를 기본 저장 방식으로 사용하고 JSON 모드도 지원한다.
- `users`, `chat_history`, `quiz_results`, `weak_topics` 테이블을 생성한다.
- 기존 DB에 `correct_count`, `weakness_type`, `last_studied_at`이 없으면 자동 마이그레이션한다.
- 사용자 레코드가 없으면 최초 조회 시 자동 생성한다.
- 퀴즈 결과로 주제별 정답·오답·전체 시도와 오답률을 다시 계산한다.
- 시도 1회 이하는 `학습 부족`, 오답률 80% 이상은 `심각한 취약`, 60% 이상은 `반복 오답`, 나머지는 `이해 부족`으로 분류한다.
- 퀴즈 수, 정답 수, 정확도, 취약 주제 수 등의 통계를 계산한다.

#### `src/utils/concept_mapper.py`

`concept_map.json`을 읽어 정적 개념 관계를 활용하는 추천 모듈이다.

- 공백·대소문자·부분 일치를 허용하여 개념을 찾는다.
- 특정 주제의 선행 개념을 지정 깊이까지 재귀적으로 탐색한다.
- 실제 취약 주제, 최근 주제, 시험 대비, 특정 주제의 네 모드로 학습 순서를 생성한다.
- 개념 난이도, 퀴즈 세부 주제, 후속 개념을 추천 결과에 포함한다.
- 퀴즈 출제 가능 세부 주제와 과목 목록을 조회한다.

`concept_map.json`은 JSON 기반 수작업 관계망이다. Graph DB를 사용하지는 않지만, `prerequisites`, `next_concepts`, `related_concepts`, `quiz_topics`, `difficulty`, `importance` 등의 필드로 간단한 지식 그래프 역할을 한다.

#### `src/build_vectordb.py`

원본 수업자료로부터 운영용 Vector DB를 구축하는 배치 스크립트이다.

1. `data/`를 재귀 순회하며 PDF, PPTX, IPYNB를 찾는다.
2. 확장자별 Loader로 문서를 읽는다.
3. 상위 폴더명에서 과목명을 추출한다.
4. 파일명에 규정·학칙·교육과정·졸업 등의 키워드가 있으면 `school_policy`, 그 외는 `course_material`로 분류한다.
5. 과목, 파일명, 파일 형식, 상대 경로, 문서 분류를 메타데이터에 추가한다.
6. 문서를 1,000자 크기와 200자 overlap으로 나눈다.
7. 정규화된 `jhgan/ko-sroberta-multitask` 임베딩을 CPU에서 생성한다.
8. 기존 `chroma_db/`를 삭제한 뒤 새 Chroma DB를 만든다.
9. 예제 질의로 상위 3개 결과를 출력해 검색을 점검한다.

기존 DB를 통째로 삭제하고 재구축하므로 증분 색인 기능은 없다.

#### `src/experiments/model_eval_langsmith.py`

단일 32B 구조와 역할별 모델 분리 구조를 동일 질문 집합에서 비교하는 평가 실행기이다.

- 평가 데이터셋의 필수 필드를 검사한다.
- router, RAG, quiz, general 모델을 구조별로 설정한다.
- 의도 분류 후 해당 태스크 모델을 호출한다.
- latency, GPU 메모리, 키워드 적중률을 기록한다.
- 선택적으로 32B judge 모델로 관련성, 근거성, 퀴즈 품질을 평가한다.
- LangSmith가 설치된 경우 함수에 trace decorator를 적용한다.
- 옵션을 지정하면 평가 데이터셋을 LangSmith에 업로드한다.
- 문항별 결과를 JSON/CSV로, 집계 결과를 Markdown으로 저장한다.

다만 이는 LangSmith의 완전한 평가 파이프라인을 사용하는 코드라기보다, 로컬 반복 평가를 중심으로 하고 LangSmith trace와 dataset 업로드를 선택적으로 결합한 구조이다.

#### `src/experiments/eval_dataset_sample.json`

**현재 프로젝트에는 존재하지 않는다.** `model_eval_langsmith.py`의 상단 실행 예시에만 이 파일명이 남아 있다. 따라서 현재 파일 내용이나 문항 수를 직접 설명할 수 없으며, 문서화가 갱신되지 않은 이전 샘플 경로로 판단된다. 실제 실행 시에는 존재하는 `eval_dataset_ai_tutor_core_53.json` 또는 `eval_dataset_ai_tutor_judge_18.json`을 지정해야 한다.

#### `src/experiments/eval_dataset_ai_tutor_50.json`

**현재 프로젝트에는 존재하지 않는다.** 다만 `make_eval_dataset.py`가 이 경로를 출력 대상으로 지정하고 있어 생성 산출물의 의도된 파일명이다. 파일명에는 `50`이 남아 있지만 현재 생성 스크립트에는 실제로 53개 샘플이 정의되어 있으므로, 지금 스크립트를 실행하면 이름과 문항 수가 불일치하는 53문항 JSON이 생성된다. 현재 저장소에는 이를 이름까지 정리한 것으로 보이는 `eval_dataset_ai_tutor_core_53.json`이 대신 존재한다.

#### 현재 존재하는 평가 데이터셋

- `eval_dataset_ai_tutor_core_53.json`: 총 53문항. `COURSE_SEARCH` 27개, `QUIZ_GENERATION` 10개, `QUIZ_GRADING` 5개, `LEARNING_PATH` 6개, `GENERAL_HELP` 5개로 구성된다.
- `eval_dataset_ai_tutor_judge_18.json`: LLM-as-judge 실행 비용을 줄인 18문항 부분집합. `COURSE_SEARCH` 10개, `QUIZ_GENERATION` 3개, `QUIZ_GRADING` 2개, `LEARNING_PATH` 2개, `GENERAL_HELP` 1개로 구성된다.

두 파일 모두 각 샘플에 `id`, `question`, `expected_intent`, `task_type`, `keywords`를 저장한다.

---

## 3. AI Tutor Agent 전체 동작 흐름

### 3.1 전체 흐름

```text
[사용자 로그인 및 질문 입력]
            │
            ▼
[Streamlit: app.py]
  텍스트/업로드 파일을 하나의 입력으로 구성
            │
            ▼
[AIOrchestrator.process()]
  대화 저장 + 직전 퀴즈/최근 주제/clarification 상태 결합
            │
            ▼
[route_intent]
  규칙 우선 처리 + 32B LLM JSON 의도 분석 + 후처리 보정
            │
            ▼
[select_tools]
  검색 Tool / 퀴즈 처리 / 학습 서브에이전트 경로 결정
            │
      ┌─────┴───────────────┐
      ▼                     ▼
[Tool 직접 실행]       [규칙 기반 Sub-Agent]
 RAG·정책 검색          프로필·진단·학습 추천·피드백
 퀴즈 생성·채점
 일반 구현 답변
      └─────┬───────────────┘
            ▼
[generate_final_response]
  Tool 결과 또는 Agent 결과 선택
            │
            ▼
[상태 및 DB 갱신]
  대화, 퀴즈 결과, 오답률, 최근 주제 저장
            │
            ▼
[Streamlit 화면 출력 및 최근 대화 세션 JSON 저장]
```

### 3.2 단계별 설명

#### 1단계: 학번 로그인과 사용자 상태 복원

사용자가 `app.py`의 로그인 화면에 학번을 입력하면 `get_orchestrator(student_id)`가 `AIOrchestrator`를 생성한다. `UserManager.load_user()`는 해당 학번이 DB에 없으면 새 사용자 행을 만들고, 있으면 과거 대화, 퀴즈 결과, 취약 주제와 통계를 불러온다. 동시에 학번별 최근 채팅 세션 JSON을 읽어 사이드바의 최근 대화 목록을 복원한다.

현재 로그인은 학번 존재 여부나 비밀번호를 검증하는 인증 시스템이 아니라, 입력된 학번을 사용자 데이터 파티션 키로 사용하는 간편 식별 방식이다.

#### 2단계: Streamlit UI에서 질문 입력

사용자는 `st.chat_input`으로 질문을 입력한다. 파일을 함께 첨부한 경우 확장자별 파서가 텍스트를 추출하고, 질문·파일명·경고·본문을 하나의 긴 프롬프트로 조합한다. 화면에는 요약된 업로드 카드가 표시되지만 오케스트레이터에는 추출 본문까지 전달된다.

#### 3단계: `AIOrchestrator.process()`의 상태 구성

오케스트레이터는 다음 정보를 `OrchestratorState`에 넣는다.

- 현재 사용자 입력과 전체 대화 메시지
- 사용자 프로필 및 취약 주제
- 직전 퀴즈 정답 메타데이터와 퀴즈 주제
- 마지막 채점 결과
- 최근 학습 주제
- 처리 중인 clarification 상태

사용자 입력은 먼저 SQLite의 `chat_history`에 저장된다. 직전 퀴즈가 있고 입력이 숫자 답안이면 clarification보다 채점을 우선한다.

#### 4단계: 의도 분석

`route_intent()`가 `classify_intent_info()`를 호출한다. 분류는 혼합 방식이다.

1. 숫자형 답안, 명시적 개인 통계 문구, 복습 퀴즈 문구는 규칙으로 먼저 확정한다.
2. 그 외 입력은 `qwen2.5:32b`에 보내 JSON으로 의도, 과목, 주제, 주제 출처, clarification 필요 여부를 얻는다.
3. JSON 파싱 실패 시 키워드 기반 fallback을 적용한다.
4. 일반 구현 요청, 학습 전략 요청, 잘못 분류된 채점 요청 등을 후처리 규칙으로 보정한다.

#### 5단계: 의도에 따른 Tool 또는 Agent 선택

`select_tools()`와 `route_to_agent_or_tools()`가 다음과 같이 실행 경로를 결정한다.

| 의도 | 실행 경로 |
|---|---|
| `SEARCH` | 전체 자료용 `search_course_info`를 ReAct Agent에서 호출 |
| `COURSE_SEARCH` | 과목 감지 시 해당 과목 필터 검색, 아니면 전체 수업자료 검색 후 RAG 답변 생성 |
| `POLICY_SEARCH` | `school_policy` 메타데이터 검색 후 근거 기반 답변 생성 |
| `GENERAL_HELP` | 자료 검색 없이 32B LLM이 일반 구현·설계 답변 생성 |
| `QUIZ` | 수업자료 검색 후 구조화된 객관식 퀴즈 생성 |
| `GRADING` | 직전 퀴즈의 내부 정답과 사용자 입력을 직접 비교 |
| `PROFILE` | 학습자 프로필 요약 함수 실행 |
| `DIAGNOSIS` | 취약 주제 진단 함수 실행 |
| `LEARNING` | 취약 주제와 개념 맵 기반 학습 순서 추천 |
| `FEEDBACK` | 이전 응답에 대한 유형별 피드백 처리 |

#### 6단계: RAG 검색과 답변 생성

수업 질문이면 질의 임베딩으로 Chroma에서 유사 문서 청크를 검색한다. 과목명이 있으면 `subject` 메타데이터로 범위를 제한하며, 일반 수업자료 검색은 `course_material`, 학사 질문은 `school_policy`로 필터링한다. 검색된 청크와 출처 정보를 프롬프트에 넣고 32B LLM이 최종 설명을 생성한다.

프롬프트는 자료에 없는 내용을 구분하고, 규정·졸업요건처럼 정확성이 필요한 사항을 임의로 단정하지 않도록 지시한다.

#### 7단계: 퀴즈 생성 또는 채점

퀴즈 요청은 명시 주제, 과목명, 직전 퀴즈 주제, 최근 학습 주제, 최상위 취약 주제 순으로 적절한 주제를 선택한다. `quiz_tools.create_quiz()`는 관련 자료를 검색하고 LLM으로 최대 5개 문제를 생성한다.

채점 요청은 현재 세션의 `current_quiz`에 저장된 정답을 이용한다. 문제별 정답 여부, 전체 점수, 해설과 출처를 반환한다. 자연어 의미 채점이 아니라 객관식 번호 비교이므로 재현성이 높다.

#### 8단계: 학습 추천과 사용자 통계

학습 추천은 `weak_topics_list`와 `concept_mapper`를 사용한다. 취약 주제의 선행 개념을 재귀 탐색하고, 난이도·핵심 학습 포인트·후속 개념을 포함한 순서를 만든다. 사용자 통계 요청은 DB의 퀴즈 수, 평균 정확도, 취약 주제를 요약한다.

#### 9단계: 파일 업로드 분석

업로드 파일은 별도의 Vector DB에 영구 반영되지 않는다. `app.py`가 현재 요청 시점에 텍스트를 추출해 사용자 질문과 함께 오케스트레이터 입력에 직접 붙이는 in-context 분석 방식이다. 따라서 업로드 문서는 해당 요청의 문맥으로만 사용되며, 긴 문서는 설정된 글자 수에서 잘린다.

#### 10단계: 최종 응답과 기록 저장

`generate_final_response()`는 서브에이전트 결과가 있으면 이를 우선하고, 그렇지 않으면 검색·퀴즈·일반 답변 결과를 사용한다. 이후 다음 상태를 갱신한다.

- assistant 응답을 `chat_history`에 저장
- 생성된 퀴즈 메타데이터와 주제를 런타임에 유지
- 정상 채점된 각 문제를 `quiz_results`에 개별 저장
- 주제별 정답·오답·오답률 및 취약 유형을 갱신
- 새로운 수업 질문이면 최근 학습 주제를 갱신
- Streamlit 최근 대화와 오케스트레이터 상태를 학번별 JSON에 저장

---

## 4. 구현된 핵심 기능과 코드 위치

| 기능 | 주요 구현 위치 | 구현 설명 |
|---|---|---|
| 학번 기반 로그인 | `src/app.py`의 `render_login()`, `get_orchestrator()` | 학번을 입력받아 사용자별 오케스트레이터와 기록을 로드한다. 비밀번호 검증은 없다. |
| 수업자료 Vector DB 구축 | `src/build_vectordb.py`의 `build_vector_db()` | PDF/PPTX/IPYNB 적재, 메타데이터 부여, 텍스트 분할, 임베딩, Chroma 저장을 수행한다. |
| 수업자료 기반 RAG 답변 | `src/tools/search_tools.py`, `ai_orchestrator.py`의 `_generate_answer_from_retrieved_context()` | Chroma 검색 결과를 프롬프트 문맥으로 넣어 32B LLM이 답변한다. |
| Intent 분석 | `ai_orchestrator.py`의 `classify_intent_info()`, `_fallback_intent_info()` | LLM JSON 분류와 정규식·키워드 규칙을 결합한다. |
| Tool 라우팅 | `ai_orchestrator.py`의 `select_tools()`, `route_to_agent_or_tools()`, `call_tools_directly()` | 의도와 상태에 따라 검색, 퀴즈, 채점, 일반 답변 또는 서브에이전트로 분기한다. |
| 퀴즈 생성 | `src/tools/quiz_tools.py`의 `create_quiz()`, `_create_single_quiz()` | RAG 문맥을 기반으로 4지선다 JSON을 생성하고 형식을 검증한다. |
| 자동 채점 | `quiz_tools.py`의 `grade_quiz_answer()`, `ai_orchestrator.py`의 `_handle_quiz_grading()` | 세션에 숨겨 둔 정답 번호와 사용자 답안을 직접 비교한다. |
| 사용자별 학습 기록 저장 | `src/utils/user_manager.py`의 `save_chat_message()`, `save_quiz_result()` | SQLite 또는 JSON에 대화·퀴즈 결과를 학번별 저장한다. |
| 취약 주제 분석 | `user_manager.py`의 `_update_weak_topics_*()`, `_classify_weakness_type()` | 주제별 누적 오답률과 취약 유형을 계산한다. |
| 취약 주제 기반 복습 추천 | `ai_orchestrator.py`의 `run_teaching_strategy_agent()`, `src/utils/concept_mapper.py`의 `recommend_study_order()` | 취약 주제와 선행 개념 관계를 결합해 학습 순서를 만든다. |
| 복습 퀴즈 생성 | `ai_orchestrator.py`의 `_looks_like_review_quiz_request()`, `select_tools()` | “복습/오답/취약 주제 퀴즈” 요청이면 DB의 최상위 취약 주제를 자동 선택해 기존 퀴즈 생성기로 전달한다. |
| 사용자 통계 조회 | `UserManager._calculate_stats()`, `AIOrchestrator.get_user_stats()`, `app.py`의 `render_stats_view()` | 퀴즈 수, 정답 수, 정확도, 취약 주제를 계산·표시한다. |
| 파일 업로드 문서 분석 | `app.py`의 `parse_*()`, `extract_text_from_uploaded_file()`, `build_multi_file_user_inputs()` | 여러 형식의 문서를 텍스트로 추출해 현재 LLM 입력 문맥에 포함한다. |
| 최근 대화 저장·복원 | `app.py`의 `save_current_chat()`, `load_chat_sessions_from_disk()`, `open_chat_session()` | UI 메시지와 퀴즈·최근 주제·clarification 상태를 학번별 JSON에 최대 30세션 저장한다. |
| 전체 대화 영구 저장 | `UserManager.save_chat_message()`와 `AIOrchestrator.process()` | 모든 사용자·assistant 메시지를 SQLite `chat_history`에 저장한다. |
| 대화 맥락 복원 | `AIOrchestrator._load_user_data()`, `_restore_last_learning_topic_from_history()` | DB 대화를 LangChain 메시지로 복원하고 최근 20개 사용자 메시지에서 마지막 학습 주제를 추정한다. |

### 구현상 주의할 점

- 최근 대화에는 두 종류의 저장이 공존한다. SQLite는 전체 메시지 기록과 통계용이고, `src/data/chat_sessions/*.json`은 ChatGPT형 대화 목록과 런타임 상태 복원용이다.
- `src/tools/user_profile_tools.py`에는 Pydantic 기반 프로필 모델과 인메모리 추천 예제가 있지만, 현재 메인 오케스트레이터는 이 모듈을 사용하지 않고 `utils/user_manager.py`의 SQLite 데이터를 직접 사용한다.
- “다중 에이전트”라는 명칭을 쓰지만 현재 프로필·진단·추천·피드백 서브에이전트는 독립 LLM 프로세스가 아니라 오케스트레이터 내부의 규칙 기반 함수이다.

---

## 5. 모델 사용 구조

### 5.1 초기 및 현재 프로덕션 구조: 단일 32B 중심

`src/config.py`에서 `LLM_MODEL`과 `QUIZ_LLM_MODEL`은 모두 `qwen2.5:32b`로 설정되어 있다.

```text
사용자 입력
   └─ qwen2.5:32b: 의도 분류
        ├─ qwen2.5:32b: RAG 답변
        ├─ qwen2.5:32b: 퀴즈 생성
        └─ qwen2.5:32b: 일반 답변
```

장점은 다음과 같다.

- 모든 태스크에서 상대적으로 높은 언어 이해와 생성 품질을 기대할 수 있다.
- 모델별 출력 성향 차이가 적어 프롬프트와 운영 구성이 단순하다.
- 복합적인 한국어 의도나 퀴즈 생성 품질을 안정적으로 처리하기 쉽다.

단점은 다음과 같다.

- 간단한 의도 분류에도 32B 모델을 호출하므로 초기 응답 시간이 크다.
- 수업 질문은 일반적으로 의도 분류와 답변 생성의 두 번 LLM 호출이 필요하다.
- 퀴즈 여러 개는 문제 수만큼 32B 모델을 반복 호출하므로 지연이 더욱 증가한다.
- GPU 메모리와 전력·운영 자원 요구량이 높다.

### 5.2 개선 실험 구조: 역할별 모델 분리

`model_eval_langsmith.py`의 `multi_slm` 설정은 다음과 같다.

```text
사용자 입력
   └─ qwen2.5:7b: intent/router
        ├─ qwen2.5:14b: RAG 답변
        ├─ qwen2.5:32b: 퀴즈 생성
        └─ qwen2.5:14b: 일반 답변
```

| 역할 | 단일 구조 | 역할별 구조 | 분리 목적 |
|---|---|---|---|
| Intent 분류 | 32B | 7B | 짧은 분류 작업의 latency 절감 |
| RAG 답변 | 32B | 14B | 검색 문맥이 있으므로 중형 모델로 비용·속도 개선 시도 |
| 퀴즈 생성 | 32B | 32B | 정답·보기·해설 품질을 위해 큰 모델 유지 |
| 일반 답변 | 32B | 14B | 범용 설명의 응답 속도 개선 |

이 구조는 엄밀히 말해 모든 역할을 SLM으로 바꾼 구조는 아니다. 퀴즈와 judge는 여전히 32B를 사용하므로 **역할별 혼합 크기 모델 구조**라고 부르는 것이 정확하다.

### 5.3 두 구조의 차이

- 단일 구조는 품질과 구현 단순성을 우선한다.
- 역할별 구조는 태스크 난이도에 맞는 모델을 배치하여 평균 latency를 낮춘다.
- 역할별 구조에서는 router 오류가 뒤 단계 전체의 오류로 전파될 수 있다.
- 작은 router가 의도를 잘못 분류하면 우수한 RAG 모델이 있어도 올바른 도구가 호출되지 않는다.
- 모델을 여러 크기로 운영하면 Ollama 모델 로딩과 GPU 메모리 교체 비용도 고려해야 한다.
- 현재 메인 앱은 역할별 설정을 사용하지 않으며, 개선 구조는 평가 코드에만 구현되어 있다.

### 5.4 별도 3B Intent SLM 파인튜닝 실험

`src/slm_finetune/`에는 `Qwen/Qwen2.5-3B-Instruct`를 LoRA로 의도분류에 특화하는 독립 실험이 존재한다. train/valid/test JSONL, 학습 스크립트, 어댑터와 결과가 포함되어 있다. 저장 결과에서는 파인튜닝 전 intent 정확도 18.75%, 파인튜닝 후 25.0%로 개선되었으나 절대 정확도는 낮다. JSON 유효율도 56.25%에서 68.75%로 개선되었다. 이 모델은 아직 `AIOrchestrator.classify_intent_info()`에 연결되지 않았다.

---

## 6. 성능 평가 구조

### 6.1 LangSmith 기반 평가 코드 구성

`src/experiments/model_eval_langsmith.py`의 평가 순서는 다음과 같다.

1. CLI 인자로 데이터셋, 출력 폴더, 비교 구조, judge 사용 여부를 받는다.
2. JSON 데이터셋을 로드하고 `question`, `expected_intent`를 검증한다.
3. 각 구조의 router 모델로 의도를 분류한다.
4. 예측 의도가 `COURSE_SEARCH`이면 RAG 모델, `QUIZ_GENERATION`이면 quiz 모델, 나머지는 general 모델을 호출한다.
5. 전체 수행 시간을 `perf_counter()`로 측정하고 가능한 경우 `nvidia-smi`로 GPU 메모리를 기록한다.
6. 예상 의도와 예측 의도를 비교하고 키워드 적중률을 계산한다.
7. judge 활성화 시 32B 모델로 답변 관련성, RAG 근거성, 퀴즈 품질을 평가한다.
8. 각 함수는 LangSmith가 설치되어 있으면 `traceable`로 감싸진다.
9. `--upload-langsmith-dataset` 옵션을 주면 입력과 정답 의도를 LangSmith Dataset에 업로드한다.
10. 전체 문항을 구조별로 반복한 뒤 JSON, CSV, Markdown으로 저장한다.

중요한 차이는 평가 스크립트가 운영용 `AIOrchestrator.process()` 전체를 호출하는 것이 아니라, 자체 단순 router와 task 함수를 호출한다는 점이다. 또한 `QUIZ_GRADING`, `LEARNING_PATH`, `PROFILE_QUERY`도 평가 시에는 전용 운영 로직이 아니라 general 모델 응답 경로로 처리된다. 따라서 이 결과는 “전체 운영 시스템 종단 간 평가”보다 “모델 배치 구조 비교 실험”으로 해석하는 것이 타당하다.

### 6.2 평가 데이터셋 JSON 구조

```json
{
  "id": "rag_001",
  "question": "RAG 프로세스를 단계별로 설명해줘",
  "expected_intent": "COURSE_SEARCH",
  "task_type": "COURSE_SEARCH",
  "keywords": ["RAG", "검색", "생성", "문서"]
}
```

- `id`: 문항 식별자이며 주로 `rag_`, `quiz_`, `grading_`, `path_`, `general_` 등의 접두사를 사용한다.
- `question`: 모델에 입력할 한국어 사용자 질문이다.
- `expected_intent`: 정답 의도 label이다.
- `task_type`: judge 적용 대상을 결정하는 태스크 유형이다.
- `keywords`: 응답에 포함되어야 할 핵심어로, 단순 키워드 적중률 계산에 사용된다.

평가 스크립트의 허용 의도는 `COURSE_SEARCH`, `QUIZ_GENERATION`, `QUIZ_GRADING`, `LEARNING_PATH`, `PROFILE_QUERY`, `GENERAL_HELP`의 6개이다. 운영 오케스트레이터의 10개 의도 집합과 동일하지 않으므로 논문 실험 설계 시 label 체계를 통일할 필요가 있다.

### 6.3 평가 지표

#### Intent 정확도

```text
Intent Accuracy = 올바르게 분류한 문항 수 / 전체 문항 수 × 100
```

`predicted_intent == expected_intent`이면 1, 아니면 0으로 기록한 뒤 구조별 평균을 계산한다.

#### Latency

router 분류 시작부터 task 모델 응답 완료까지의 경과 시간을 초 단위로 측정한다. RAG 검색 시간도 포함된다. 단, 모델 cold start, 반복 횟수, 동시성 및 하드웨어 조건을 별도로 통제하지 않으므로 논문에서는 warm-up과 반복 측정 조건을 추가하는 것이 필요하다.

#### Answer Relevance

32B judge 모델이 질문과 답변의 관련성을 1~5점으로 평가한다.

- 1점: 질문과 거의 무관
- 3점: 일부 관련되지만 부족
- 5점: 질문 의도에 매우 적절

#### RAG Faithfulness

검색 문맥이 제공된 RAG 문항에 대해, 답변이 문맥에 의해 뒷받침되는 정도를 0~1로 평가한다. judge 입력에는 검색 문맥 앞 6,000자만 사용된다.

- 0: 문맥과 무관하거나 환각이 많음
- 0.5: 일부 근거 존재
- 1: 대부분 문맥에 충실

#### Quiz Quality

생성된 객관식 퀴즈의 명확성, 보기 4개의 적절성, 정답·해설의 타당성을 judge 모델이 1~5점으로 평가한다.

#### 보조 지표

- `keyword_hit_rate`: 기대 키워드 중 답변에 포함된 비율
- `gpu_memory_before_mb`, `gpu_memory_after_mb`: 실행 전후 GPU 메모리 사용량
- `intent_confidence`: router가 생성한 0~1 신뢰도

### 6.4 현재 저장된 대표 평가 결과

judge가 활성화된 53문항 결과(`outputs/model_eval_core53_judge`)는 다음과 같다.

| 구조 | Intent 정확도 | 평균 latency | 답변 관련성 | RAG 근거성 | 퀴즈 품질 |
|---|---:|---:|---:|---:|---:|
| 단일 32B | 100.00% | 16.003초 | 4.736/5 | 0.678/1 | 4.1/5 |
| 역할별 모델 | 92.45% | 8.437초 | 4.472/5 | 0.515/1 | 3.0/5 |

이 결과에서는 역할별 구조의 평균 지연시간이 약 47.3% 감소했지만 intent 정확도는 7.55%p, RAG 근거성은 0.163, 퀴즈 품질은 1.1점 낮아졌다. 다만 단일 실행, LLM-as-judge 자기평가, 태스크별 표본 불균형 등의 영향이 있으므로 통계적 유의성을 주장하기 전에 반복 실험이 필요하다.

18문항 judge 부분집합에서는 단일 32B가 intent 100%, 17.077초이고 역할별 구조가 intent 77.78%, 8.015초였다. 데이터셋 구성에 따라 성능 차이가 크게 변하므로 평가셋 확대와 교차 검증이 요구된다.

### 6.5 결과 저장 경로

기본 출력은 `outputs/model_eval/`이며 `--output-dir`로 변경할 수 있다.

```text
outputs/<실험 폴더>/
├── model_eval_results.json   # 문항별 상세 결과
├── model_eval_results.csv    # 분석용 표 형식
└── model_eval_summary.md     # 구조별 평균 요약
```

현재 저장소에는 기본 평가, core53 judge/no-judge, router 수정 후 no-judge, judge18 결과가 각각 별도 폴더에 보관되어 있다. LangSmith를 활성화한 경우 trace는 환경 변수에 지정된 LangSmith 프로젝트에 원격 저장되며, 데이터셋 이름 기본값은 `ai-tutor-model-optimization`이다.

---

## 7. 현재 프로젝트의 한계점

### 7.1 단일 32B 모델의 응답 시간

현재 앱은 간단한 intent 분류에도 32B 모델을 사용한다. 수업 질문은 일반적으로 분류와 답변 생성의 두 번 호출이 발생하고, 여러 퀴즈는 문제마다 추가 호출된다. 실제 저장된 core53 실험에서도 단일 32B의 평균 latency가 약 16초로 측정되어 상호작용형 튜터에서 체감 지연이 크다.

개선 방향은 3B/7B 분류기, 캐시, 규칙 기반 fast path, 스트리밍 응답, 모델 상주 및 요청 병렬화이다.

### 7.2 다중 SLM 사용 시 정확도 저하 가능성

역할별 모델은 속도를 크게 줄이지만 작은 router의 잘못된 분류가 잘못된 Tool 호출로 이어진다. 현재 결과에서도 단일 32B보다 intent 정확도와 RAG 근거성이 낮다. 독립 3B LoRA 실험의 intent 정확도도 25%로 운영 적용 수준에 미치지 못한다.

개선 방향은 데이터 확대, class balance, hard negative 문항, 규칙·SLM 혼합 router, confidence threshold에 따른 32B fallback이다.

### 7.3 스캔 PDF OCR 제한

`build_vectordb.py`의 `PyPDFLoader`와 `app.py`의 PyMuPDF/pypdf/PyPDF2는 PDF 텍스트 레이어를 읽는 방식이다. 이미지로만 구성된 스캔 PDF에 대한 OCR 단계가 없기 때문에 추출 결과가 비거나 품질이 크게 떨어질 수 있다.

개선 방향은 페이지 이미지화 후 PaddleOCR, EasyOCR, Tesseract 등의 한국어 OCR 적용과 OCR confidence 기반 검수이다.

### 7.4 학습자 수준별 난이도 조절 한계

운영 DB는 정답 여부와 주제별 오답률은 저장하지만 문항 난이도, 학습자 숙련도, 응답 시간, 시도 횟수별 성장 곡선을 모델링하지 않는다. `concept_map.json`에 개념 난이도가 있으나 퀴즈 프롬프트와 개인별 수준 조절에 직접 반영되지 않는다. 따라서 초급·중급·고급 학습자에게 체계적으로 다른 문제를 제공하는 적응형 튜터 기능은 제한적이다.

개선 방향은 문항 난이도 label, IRT(Item Response Theory), BKT/Deep Knowledge Tracing, 최근 성과 기반 적응형 난이도 정책 도입이다.

### 7.5 Graph DB 미사용에 따른 개념 관계 탐색 한계

현재 개념 관계는 정적 JSON에 수작업으로 저장되고, 재귀 함수로 선행 개념만 탐색한다. 대규모 개념 추가, 양방향 탐색, 관계 가중치, 과목 간 연결, 학습 경로 질의 및 시각화에 한계가 있다. 새로운 수업자료가 Vector DB에 추가되어도 개념 맵은 자동 갱신되지 않는다.

개선 방향은 Neo4j 등 Graph DB에 개념·과목·자료·문항·학습자를 노드로 구성하고 GraphRAG 또는 하이브리드 검색을 적용하는 것이다.

### 7.6 추가로 확인된 기술적 한계

- **인증 보안**: 학번만 입력하면 해당 사용자의 기록을 볼 수 있어 실제 서비스용 인증으로는 부족하다.
- **데이터 중복 구조**: 루트, `src/`, `src/orchestrator/`에 여러 `user_data.db`가 있고 Chroma DB도 복수 위치에 있어 경로 혼동 가능성이 있다. 실제 기본 설정은 `src/user_data.db`와 루트 `chroma_db/`를 사용한다.
- **검색 fallback 문제**: 메타데이터 필터가 실패하면 전체 검색으로 전환되므로 과목 또는 정책 범위를 벗어난 결과가 섞일 수 있다.
- **고정 top-k**: 검색 결과 수가 주로 10 또는 15로 고정되어 있으며 질문별 동적 조절, reranker, relevance threshold가 없다.
- **증분 색인 부재**: Vector DB 재구축 시 기존 디렉터리를 삭제하며 변경 문서만 갱신할 수 없다.
- **업로드 문서 비영속성**: 첨부 파일은 현재 prompt에 직접 삽입될 뿐 별도 색인·재사용되지 않는다.
- **컨텍스트 절단**: 파일당·전체 문자 제한과 judge의 context 6,000자 제한으로 중요한 후반 정보가 누락될 수 있다.
- **세션 복원 불완전성**: 최근 학습 주제는 과거 메시지를 다시 LLM 분류하여 추정하므로 느리고 비결정적일 수 있다. 새 채팅 초기화에서 `last_learning_topic`을 명시적으로 비우지 않는 부분도 있어 대화 간 주제가 남을 가능성이 있다.
- **평가와 운영 불일치**: 실험 router의 6개 label과 운영 router의 10개 label이 다르고, 평가 코드가 실제 오케스트레이터 전체 경로를 실행하지 않는다.
- **LLM-as-judge 편향**: 생성과 평가에 같은 계열의 Qwen 32B를 사용하므로 자기 선호 편향이 존재할 수 있다.
- **테스트·패키지 명세 부족**: 저장소 루트에 자동화된 단위 테스트와 통합 테스트, 공통 requirements 또는 pyproject 명세가 없다.
- **민감정보 관리**: 대화와 업로드 본문이 로컬 DB/JSON에 평문으로 저장될 수 있어 보존 기간, 암호화, 삭제 정책이 필요하다.

---

## 8. 졸업논문 연구 주제 후보

### 후보 1. 역할별 LLM 분리를 통한 AI Tutor의 응답 속도–품질 최적화

**예시 제목**  
“수업자료 기반 AI Tutor에서 역할별 언어모델 라우팅이 응답 지연시간과 답변 품질에 미치는 영향”

**연구 내용**

- 단일 32B 구조와 3B/7B/14B/32B 혼합 구조를 비교한다.
- intent 정확도, latency, RAG faithfulness, quiz quality, GPU 메모리를 측정한다.
- confidence 기반 큰 모델 fallback이나 task별 모델 선택 정책을 추가 비교한다.

**장점**

- 현재 비교 코드, 데이터셋, 결과 파일이 이미 있어 추가 실험으로 발전시키기 쉽다.
- 정량 지표가 명확하고 기존 결과에서 속도–품질 trade-off가 실제로 관찰된다.
- 시스템 논문으로서 아키텍처 개선과 실험 분석을 함께 제시할 수 있다.

**단점**

- 현재 평가가 단회 실행이며 운영 오케스트레이터와 완전히 동일하지 않다.
- 다양한 하드웨어와 모델을 준비해야 실험의 일반화 가능성이 높아진다.
- judge 모델의 편향을 줄이기 위한 사람 평가 또는 다른 모델 평가가 필요하다.

### 후보 2. 학습 이력과 개념 관계를 결합한 개인화 복습 추천

**예시 제목**  
“퀴즈 오답 이력과 선수 개념 관계망을 활용한 개인화 학습 경로 추천 시스템”

**연구 내용**

- 주제별 오답률과 취약 유형을 학습자 상태로 사용한다.
- 정적 개념 맵 또는 Graph DB의 선수 관계를 이용해 복습 순서를 생성한다.
- 단순 오답률 추천, 개념 관계 추천, Graph 기반 추천의 효과를 비교한다.

**장점**

- 사용자 DB, 취약 주제 계산, 개념 맵, 추천 함수가 이미 구현되어 있다.
- 교육공학적 의미가 크고 AI Tutor의 개인화 기능을 연구 중심으로 설명하기 좋다.
- 향후 Graph DB 도입과 자연스럽게 연결된다.

**단점**

- 실제 학습 향상 효과를 입증하려면 학생 대상 장기간 사용자 실험이 필요하다.
- 현재 개념 맵이 수작업이며 범위가 제한적이다.
- 오답률만으로는 학습자의 진짜 숙련도를 충분히 추정하기 어렵다.

### 후보 3. RAG와 GraphRAG의 수업자료 질의응답 성능 비교

**예시 제목**  
“대학 수업자료 질의응답에서 Vector RAG와 지식 그래프 기반 GraphRAG의 성능 비교”

**연구 내용**

- 현재 Chroma 기반 Vector RAG를 기준선으로 설정한다.
- 개념·선수 관계·자료 출처를 Graph DB에 구성한다.
- 단일 개념 질문, 다중 개념 관계 질문, 학습 경로 질문에서 검색 정확도와 근거성을 비교한다.

**장점**

- 현재 시스템의 명확한 한계인 관계 탐색 문제를 직접 해결한다.
- 기술적 신규성과 확장성이 높다.
- 검색 정확도, 경로 품질, 답변 faithfulness 등 다양한 지표를 설계할 수 있다.

**단점**

- Graph DB 스키마와 데이터 구축 작업이 새로 필요하다.
- 642개 자료에서 개념과 관계를 추출·정제하는 비용이 크다.
- 졸업 일정이 짧다면 구현 범위가 과도해질 수 있다.

### 후보 4. 한국어 수업자료 RAG에서 문서 전처리·검색 전략의 영향

**예시 제목**  
“한국어 대학 강의자료 RAG에서 청크 크기와 재순위화 전략이 답변 근거성에 미치는 영향”

**연구 내용**

- 청크 크기와 overlap, top-k, 과목 메타데이터 필터, reranker 유무를 조합해 비교한다.
- 검색 recall, context precision, answer relevance, faithfulness를 측정한다.
- PDF/PPTX/IPYNB 형식별 성능 차이도 분석한다.

**장점**

- 현재 642개 수업자료와 Chroma 구축 코드가 있어 실험 기반이 충분하다.
- 변수 통제가 비교적 쉽고 RAG 논문 구조가 명확하다.
- 대규모 모델 파인튜닝 없이도 실험할 수 있다.

**단점**

- 정답 근거 문서를 표시한 retrieval ground truth를 새로 구축해야 한다.
- OCR이 필요한 스캔 문서는 별도 처리하지 않으면 결과를 왜곡할 수 있다.
- 청크 실험마다 Vector DB를 재구축해야 해 시간이 소요된다.

### 후보 5. 퀴즈 결과 기반 적응형 난이도 조절 AI Tutor

**예시 제목**  
“학습자 퀴즈 이력을 활용한 적응형 난이도 조절 및 문제 추천 AI Tutor 설계”

**연구 내용**

- 현재 오답률 저장 구조에 문항 난이도와 개념별 숙련도를 추가한다.
- 규칙 기반 난이도 조절과 IRT/BKT 기반 정책을 비교한다.
- 정답률, 학습 지속성, 문제 난이도 적합도, 사전·사후 평가 향상을 측정한다.

**장점**

- 교육용 AI 시스템으로서 개인화 기여가 분명하다.
- 기존 퀴즈 생성·채점·기록 기능을 직접 확장할 수 있다.
- 사용자 연구와 알고리즘 연구를 결합할 수 있다.

**단점**

- 문항 난이도 보정과 충분한 학습자 데이터가 필요하다.
- LLM 생성 문항의 난이도를 일관되게 통제하기 어렵다.
- 실험 기간과 참여자 확보가 연구 성공에 큰 영향을 준다.

### 8.1 현재 구현 상태에서 가장 적합한 주제

가장 적합한 주제는 **후보 1: 역할별 LLM 분리를 통한 AI Tutor의 응답 속도–품질 최적화**이다.

추천 이유는 다음과 같다.

1. 단일 32B와 역할별 7B/14B/32B 구조가 이미 코드로 구현되어 있다.
2. 53문항과 18문항 평가 데이터셋, judge/no-judge 결과가 이미 존재한다.
3. latency 감소와 정확도·근거성 저하라는 연구 질문이 실제 결과에서 확인된다.
4. 추가 개발 범위가 명확하다. 운영 오케스트레이터에 역할별 모델 설정을 통합하고, 반복 실행·사람 평가·통계 검정을 보강하면 된다.
5. 제한된 졸업논문 기간 안에 시스템 구현, 비교 실험, 정량 분석을 모두 완성할 가능성이 가장 높다.

권장 연구 질문은 다음과 같다.

- RQ1: 역할별 소형 모델 분리는 단일 32B 모델 대비 평균 응답시간을 얼마나 줄이는가?
- RQ2: 모델 축소가 intent 정확도, RAG faithfulness, quiz quality에 미치는 영향은 무엇인가?
- RQ3: confidence 기반 32B fallback은 속도 이점을 유지하면서 품질 저하를 완화할 수 있는가?
- RQ4: 태스크 유형에 따라 최적의 모델 크기는 어떻게 달라지는가?

### 8.2 논문 실험을 위한 우선 보완 사항

1. 평가 label을 운영 오케스트레이터와 동일하게 통일한다.
2. 평가 코드가 `AIOrchestrator.process()` 전체 흐름을 실행하도록 종단 간 평가기를 추가한다.
3. 각 문항·구조를 최소 3~5회 반복하고 평균, 표준편차, 신뢰구간을 보고한다.
4. warm-up, GPU, Ollama 설정, 동시 실행 수를 고정한다.
5. LLM-as-judge 외에 전문가 또는 학생 평가자를 포함한다.
6. 데이터셋을 intent별 균형 표본으로 확장하고 모호한 문항과 hard negative를 추가한다.
7. 3B/7B router의 confidence가 낮을 때만 32B로 재분류하는 계층형 구조를 비교한다.
8. 정확도뿐 아니라 end-to-end task success, 검색 출처 정확성, 사용자 만족도를 측정한다.

---

## 9. 종합 결론

본 프로젝트는 수업자료 기반 RAG, 의도 분석, Tool 라우팅, 퀴즈 생성·채점, 사용자별 기록, 취약 주제 분석, 개념 관계 기반 추천, 파일 분석 및 대화 복원을 하나의 Streamlit 애플리케이션으로 통합한 실용적인 AI Tutor 프로토타입이다. 특히 단순 챗봇을 넘어 학습 결과를 저장하고 다음 학습 행동으로 연결한다는 점이 핵심 가치이다.

현재 운영 시스템은 단일 32B 모델 중심이어서 품질은 높지만 지연시간이 크며, 역할별 모델 분리 실험은 약 절반 수준의 latency 감소 가능성과 동시에 정확도·근거성 저하 위험을 보여준다. 따라서 졸업논문에서는 이 속도–품질 절충을 중심 연구 문제로 설정하고, 실제 오케스트레이터 기반 종단 간 평가와 confidence 기반 fallback을 추가하는 방향이 가장 현실적이고 연구 가치도 높다.
