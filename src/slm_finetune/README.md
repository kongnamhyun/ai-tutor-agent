# HuggingFace SLM 파인튜닝 실험: AI Tutor Intent 분류

## 실험 목적

이 실험은 AI Tutor Agent의 사용자 질문을 **Intent (의도)** JSON으로 자동 분류하는 작은 언어 모델(Small Language Model, SLM)을 파인튜닝하는 것입니다.

기존 AI Tutor는 사용자 질문을 받을 때 다양한 의도(퀴즈 생성, 과제 채점, 학습 조언, 프로필 조회 등)를 판단해야 합니다. 이를 더 정확하고 빠르게 하기 위해 작은 전문화된 모델을 파인튜닝합니다.

## 기존 AI Tutor와의 관계

### 메인 AI Tutor (변경 없음)
- **모델**: Ollama 기반 `qwen2.5:32b` (대형 모델)
- **용도**: 실제 교육 내용 생성, 질문 답변, 피드백 제공
- **실행 경로**: `src/app.py`, `src/config.py`, `src/orchestrator/ai_orchestrator.py`
- **상태**: **수정하지 않음**

### 이 실험 (SLM 파인튜닝)
- **모델**: HuggingFace `Qwen/Qwen2.5-3B-Instruct` (소형 모델)
- **용도**: 사용자 질문 → Intent JSON 분류 (전처리 단계)
- **실행 경로**: `src/slm_finetune/` (완전히 격리됨)
- **상태**: 독립적인 실험 프로젝트

---

## 실험 구조

```
src/slm_finetune/
├── README.md (이 파일)
├── requirements_slm.txt
├── data/
│   ├── train_intent.jsonl (학습 데이터)
│   ├── valid_intent.jsonl (검증 데이터)
│   └── test_intent.jsonl (테스트 데이터)
├── scripts/
│   ├── 01_generate_intent_dataset.py (데이터셋 자동 생성)
│   ├── 02_baseline_eval.py (파인튜닝 전 평가)
│   ├── 03_train_lora.py (LoRA 파인튜닝)
│   ├── 04_finetuned_eval.py (파인튜닝 후 평가)
│   └── 05_compare_results.py (결과 비교 & 보고서 생성)
├── outputs/
│   ├── baseline_results.json
│   ├── finetuned_results.json
│   └── comparison_report.md
└── adapters/
    └── qwen2_5_3b_intent_lora/ (학습된 LoRA adapter 저장 경로)
```

---

## Intent 분류 정의

### Intent Labels (총 8가지)

| Intent | 설명 | 예시 |
|--------|------|------|
| **COURSE_SEARCH** | 수업자료 기반 개념 설명 | "강화학습이란?", "DQN 알고리즘 설명해줘" |
| **GENERAL_HELP** | 일반 구현 조언, 프로젝트 방법론 | "파이썬에서 리스트 정렬 어떻게?", "클래스 상속 예시" |
| **QUIZ** | 퀴즈 생성 요청 | "강화학습 관련 퀴즈 여러개 만들어줘" |
| **GRADING** | 정답 제출/채점 | "1", "정답은 2번" |
| **LEARNING** | 학습 순서, 공부 전략 추천 | "오늘 뭐부터 공부하면 좋을까?", "내 약점 기준으로 공부 순서 추천" |
| **PROFILE** | 학습 통계, 기록 조회 | "내 학습 통계 보여줘", "지난주 성적 어때?" |
| **POLICY_SEARCH** | 졸업요건, 학교 규정, 이수학점 | "졸업요건 알려줘", "전선 몇 학점 들어야 해?" |
| **FEEDBACK** | 이전 답변 수정/불만/오류 지적 | "아까 설명 이상한데 다시 해줘", "이건 틀렸어" |

### Topic (선택사항)
질문에서 명시적으로 언급된 학습 주제:
- "강화학습", "기계학습", "자연어처리", "컴퓨터비전", "시스템프로그래밍" 등

### Topic Source
Topic이 어디서 유래했는지:
- `explicit`: 사용자가 질문에서 직접 언급
- `previous_learning`: 이전 학습 기록에서 유추
- `previous_quiz`: 이전 퀴즈에서 유추
- `none`: 없음

### JSON 출력 형식

```json
{
  "intent": "QUIZ",
  "topic": "강화학습",
  "topic_source": "explicit",
  "needs_clarification": false
}
```

---

## 데이터셋 설명

### 구성
- **총 데이터**: 100+ 샘플
- **학습 데이터**: 70% (약 70개)
- **검증 데이터**: 15% (약 15개)
- **테스트 데이터**: 15% (약 15개)

### 데이터 형식 (JSONL)

각 줄은 하나의 샘플:
```jsonl
{"instruction": "사용자 질문을 AI Tutor의 intent JSON으로 분류하세요.", "input": "강화학습 관련 퀴즈 여러개 만들어줘", "output": "{\"intent\":\"QUIZ\",\"topic\":\"강화학습\",\"topic_source\":\"explicit\",\"needs_clarification\":false}"}
```

### 데이터 특성
- 한국어 질문 위주
- AI Tutor 현재 기능과 관련된 실제 사용 사례
- 다양한 의도 분류 포함
- 같은 의도 내 여러 표현 방식 포함

---

## 실행 순서

### Step 1: 환경 설정
```bash
cd ~/AI\ Agent/src/slm_finetune
pip install -r requirements_slm.txt
```

### Step 2: 데이터셋 생성
```bash
python scripts/01_generate_intent_dataset.py
```
생성되는 파일:
- `data/train_intent.jsonl`
- `data/valid_intent.jsonl`
- `data/test_intent.jsonl`

### Step 3: 파인튜닝 전 평가
```bash
python scripts/02_baseline_eval.py
```
생성되는 파일:
- `outputs/baseline_results.json`

결과:
- Intent 분류 정확도
- Topic 추출 정확도
- JSON 형식 유효성 (%)

### Step 4: LoRA 파인튜닝 학습
```bash
python scripts/03_train_lora.py
```
생성되는 파일:
- `adapters/qwen2_5_3b_intent_lora/adapter_config.json`
- `adapters/qwen2_5_3b_intent_lora/adapter_model.bin`

학습 파라미터:
- Epochs: 2~3
- Batch Size: 1~2
- Gradient Accumulation Steps: 사용
- Learning Rate: 2e-4

### Step 5: 파인튜닝 후 평가
```bash
python scripts/04_finetuned_eval.py
```
생성되는 파일:
- `outputs/finetuned_results.json`

### Step 6: 결과 비교 & 보고서 생성
```bash
python scripts/05_compare_results.py
```
생성되는 파일:
- `outputs/comparison_report.md`

---

## 평가 지표

### 1. Intent Accuracy
파인튜닝 전후 모델이 올바른 Intent를 예측한 비율

### 2. Topic Accuracy
모델이 올바른 Topic을 추출한 비율 (Topic이 필요한 경우만)

### 3. Topic Source Accuracy
Topic Source를 올바르게 분류한 비율

### 4. Clarification Accuracy
needs_clarification 플래그를 올바르게 판단한 비율

### 5. JSON Valid Rate
모델 출력이 유효한 JSON인 비율 (%)

---

## 모델 선택 이유

### Qwen/Qwen2.5-3B-Instruct 선택
- **크기**: 3B (작고 효율적)
- **장점**:
  - 메모리 효율적 (기존 32B 모델보다 10배 작음)
  - 빠른 추론 속도
  - 한국어 지원 우수
  - Instruction-tuned 버전으로 즉시 사용 가능
- **단점**:
  - 32B 모델보다 정확도 낮을 수 있음 (Intent 분류는 상대적으로 간단한 작업)

### 학습 방식: LoRA
- **메모리 효율적**: 전체 모델 대신 작은 어댑터만 학습
- **빠른 학습**: 적은 파라미터만 업데이트
- **유연성**: 다양한 모델에 쉽게 적용 가능
- **QLoRA 옵션**: GPU 메모리 부족 시 4-bit quantization 사용

---

## AI Tutor Agent에 적용 가능성

이 파인튜닝된 모델을 기존 AI Tutor에 통합하면:

1. **사전 처리 단계**: 사용자 질문 → Intent JSON 분류 (빠름)
2. **의도 기반 라우팅**: 의도에 따라 다른 도구 실행
3. **성능 향상**: 메인 LLM 부하 감소, 응답 시간 단축
4. **정확성 개선**: 전문화된 Intent 분류 모델

---

## 한계점

1. **데이터 부족**: 100개 샘플은 훈련에 많이 부족할 수 있음
2. **도메인 편향**: AI Tutor 시스템에만 최적화됨
3. **정확도 트레이드오프**: 3B 모델은 32B 모델보다 성능 낮을 수 있음
4. **GPU 의존성**: 파인튜닝 및 평가를 위해 GPU 필요 (CPU only 모드 지원)
5. **새로운 의도 미지원**: 학습 데이터에 없는 새로운 의도는 분류 어려움

---

## 참고

- 이 실험은 `src/` 경로 기준으로 완전히 격리됨
- 기존 AI Tutor 코드와 무관하게 동작
- 파인튜닝된 LoRA adapter는 필요시 기존 AI Tutor에 통합 가능
