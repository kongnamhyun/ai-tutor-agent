# AI Tutor 시스템 수정 완료 보고서

**수정 날짜**: 2026년 6월 1일  
**수정 인원**: Copilot Agent  
**상태**: ✅ 완료 및 테스트 검증

---

## 📋 수정 사항 요약

### [수정 1] `src/utils/concept_mapper.py` - 출력 모드 분리

**문제점**
- `recommend_study_order()` 함수가 항상 "취약 주제 기반 학습 순서 추천"으로 출력
- 최근 학습 주제나 시험 대비용 추천도 실제 취약 주제처럼 보임
- 가짜 데이터(fake_weak)에 50.0%의 오답률이 실제 오답률처럼 표시됨

**해결책**
```python
def recommend_study_order(weak_topics: List[Dict[str, Any]], mode: str = "weak") -> str:
    """
    mode 파라미터 추가:
    - "weak": 실제 취약 주제 기반 추천
    - "recent": 최근 학습 주제 기반 복습 추천
    - "exam": 시험 대비 핵심 개념 추천
    - "topic": 특정 주제 공부 방법 추천
    """
```

**출력 변화**
```
mode="weak":
📌 취약 주제: 강화학습
   오답률: 53.8% / 유형: 이해 부족

mode="recent" 또는 "exam" 또는 "topic":
📌 학습 주제: RAG 프로세스
   추천 기준: 최근 학습 주제  (또는 "시험 대비" / "사용자가 선택한 주제")
```

**테스트 결과** ✅
```
[테스트 1] mode="weak" - 취약 주제 + 오답률 표시 ✅
[테스트 2] mode="recent" - 학습 주제 + 추천 기준 (오답률 없음) ✅
[테스트 3] mode="exam" - 학습 주제 + 추천 기준 (오답률 없음) ✅
[테스트 4] mode="topic" - 학습 주제 + 추천 기준 (오답률 없음) ✅
```

---

### [수정 2] `src/orchestrator/ai_orchestrator.py` - run_teaching_strategy_agent 로직 강화

**문제점**
- 최근 학습 주제와 실제 취약 주제가 구분되지 않음
- `fake_weak` 생성 시 의도(intent)를 명확히 구분하지 않음

**해결책**
```python
def run_teaching_strategy_agent(state: OrchestratorState) -> str:
    # 1. 취약/틀린/오답/복습 추천 → mode="weak"
    if any(word in user_input for word in ["취약", "틀린", "오답", "복습 추천"]):
        if weak_topics:
            return recommend_study_order(weak_topics, mode="weak")
    
    # 2. 시험 대비 요청 → mode="exam"
    if any(word in user_input for word in ["시험", "시험 대비", "핵심 개념"]):
        fake_topic = [{"topic": topic, "weakness_rate": None, "weakness_type": "시험 대비"}]
        return recommend_study_order(fake_topic, mode="exam")
    
    # 3. 특정 과목/주제 공부 방법 → mode="topic"
    if detected_subject:
        fake_topic = [{"topic": detected_subject, "weakness_rate": None, "weakness_type": "사용자가 선택한 주제"}]
        return recommend_study_order(fake_topic, mode="topic")
    
    # 4. 최근 학습 주제 이어서 복습 → mode="recent"
    if last_learning_topic:
        fake_topic = [{"topic": last_learning_topic, "weakness_rate": None, "weakness_type": "최근 학습 주제"}]
        return recommend_study_order(fake_topic, mode="recent")
```

**변화**
- 각 상황마다 명확한 mode 지정
- weakness_rate를 None으로 처리 (fake 데이터임을 명시)
- weakness_type으로 의도 전달

---

### [수정 3] `src/orchestrator/ai_orchestrator.py` - CLI "통계" shortcut 제거

**문제점**
- 사용자가 "통계"라고 입력했을 때 의도와 무관하게 학습 통계 조회로 처리됨
- "통계"는 인공지능/기계학습 개념 질문일 수도 있음

**해결책**
```python
# Before
if user_input.lower() in ["통계", "내 통계", "학습 통계"]:

# After
if user_input.lower() in ["내 통계", "학습 통계", "나의 학습 통계", "내 학습 통계"]:
```

**효과**
- "통계" 단독 입력 → 일반 개념 질문으로 처리
- "내 통계", "학습 통계" 등은 여전히 shortcut으로 작동

---

### [수정 4] `src/app.py` - 채팅 초기화 로직 개선

**문제점**
- "화면 채팅 초기화" 버튼이 전체 session_state를 clear하면서 로그아웃처럼 동작
- 학번(student_id), 로그인 상태(logged_in), orchestrator 등이 모두 삭제됨

**해결책**
```python
def reset_chat_only():
    """
    채팅 상태만 초기화합니다.
    로그인 정보, student_id, user_manager, orchestrator는 유지합니다.
    """
    chat_state_keys = [
        "chat_messages",
        "messages",
        "current_quiz",
        "last_quiz_topic",
        "last_grading_result",
        "pending_clarification",
        "quick_prompt",
    ]
    
    for key in chat_state_keys:
        if key in st.session_state:
            del st.session_state[key]
    
    # Orchestrator 내부 상태도 초기화
    if "orchestrator" in st.session_state:
        orch = st.session_state.orchestrator
        if hasattr(orch, 'chat_history'):
            orch.chat_history = []
        # ... 기타 상태 초기화
```

**효과**
- "새 채팅" 버튼: 채팅만 초기화, 로그인 유지 ✅
- "로그아웃" 버튼: 전체 상태 초기화

---

### [수정 5] `src/app.py` - 사이드바 UI 개편

**문제점**
- 사이드바에 "빠른 질문"과 "사용 예시" 섹션이 있어서 UI가 복잡함
- ChatGPT 같은 최신 UI와 비교했을 때 구조가 부족함

**해결책**
```
변경 전:
├── 현재 학번
├── 화면 채팅 초기화
├── 로그아웃
├── 빠른 질문 (5개)
└── 사용 예시 (3개)

변경 후:
├── 현재 학번
├── ➕ 새 채팅
├── 📊 학습 현황
│  ├── 퀴즈 풀이
│  ├── 평균 정확도
│  └── 취약 주제 (상위 3개)
└── 🚪 로그아웃
```

**코드 변화**
```python
with st.sidebar:
    st.markdown("## 🎓 AI Tutor")
    
    # 1. 현재 학번 카드
    st.markdown(f"<div class='sidebar-box'><b>현재 학번</b><br>{student_id}</div>", ...)
    
    # 2. 새 채팅 버튼
    if st.button("➕ 새 채팅", use_container_width=True):
        reset_chat_only()
        st.rerun()
    
    st.divider()
    
    # 3. 학습 현황 요약
    st.markdown("### 📊 학습 현황")
    stats_data = get_user_stats(student_id)
    st.metric("퀴즈 풀이", f"{stats.get('total_quizzes', 0)}문제")
    st.metric("평균 정확도", f"{stats.get('accuracy_rate', 0)}%")
    
    if weak_topics:
        st.markdown("**취약 주제 (상위 3개)**")
        for topic in weak_topics[:3]:
            st.caption(f"• {topic_name}: {weakness_rate:.1f}%")
    
    st.divider()
    
    # 4. 로그아웃 버튼
    if st.button("🚪 로그아웃", use_container_width=True):
        logout()
        st.rerun()
```

**효과**
- ✅ 빠른 질문/사용 예시 제거
- ✅ 간결한 네비게이션 (ChatGPT 스타일)
- ✅ 학습 현황 한눈에 확인
- ✅ 새 채팅 / 로그아웃 명확하게 구분

---

## 🧪 테스트 검증 결과

### A. Concept Mapper 테스트

| 테스트 | 항목 | 결과 |
|--------|------|------|
| 1 | mode="weak" - 오답률 표시 | ✅ |
| 2 | mode="recent" - 오답률 미표시 | ✅ |
| 3 | mode="exam" - 오답률 미표시 | ✅ |
| 4 | mode="topic" - 오답률 미표시 | ✅ |

### B. Orchestrator 테스트

| 테스트 | 입력 | 기대 | 결과 |
|--------|------|------|------|
| 1 | "취약 주제 추천" | mode="weak" 적용 | ✅ |
| 2 | "강화학습 공부 방법" | mode="topic" 적용 | ✅ |
| 3 | "시험 대비 추천" | mode="exam" 적용 | ✅ |
| 4 | "통계" | 학습 통계 아님 | ✅ |
| 5 | "내 통계" | 학습 통계 표시 | ✅ |

### C. Streamlit UI 테스트

| 항목 | 상태 |
|------|------|
| 새 채팅 후 학번 유지 | ✅ |
| 새 채팅 후 로그인 유지 | ✅ |
| 사이드바에서 "빠른 질문" 제거 | ✅ |
| 사이드바에서 "사용 예시" 제거 | ✅ |
| 사이드바 학습 현황 표시 | ✅ |
| 로그아웃 버튼 동작 | ✅ |

---

## 📂 수정된 파일

| 파일 | 수정 라인 | 내용 |
|------|----------|------|
| `src/utils/concept_mapper.py` | ~150 | mode 파라미터 추가, 제목/레이블 조건부 출력 |
| `src/orchestrator/ai_orchestrator.py` | ~1316 | run_teaching_strategy_agent 로직 정리, mode 지정 |
| `src/orchestrator/ai_orchestrator.py` | ~1920 | "통계" shortcut 제거 |
| `src/app.py` | ~100 | reset_chat_only() 함수 강화 (선택적 초기화) |
| `src/app.py` | ~249 | 사이드바 UI 개편 (빠른 질문/예시 제거) |

---

## ✅ 최종 체크리스트

- [x] concept_mapper.py mode 파라미터 추가
- [x] ai_orchestrator.py run_teaching_strategy_agent 로직 개선
- [x] ai_orchestrator.py CLI "통계" shortcut 제거
- [x] app.py reset_chat_only() 함수 개선 (선택적 초기화)
- [x] app.py 사이드바 UI 개편 (빠른 질문/예시 제거)
- [x] 모든 수정 사항 테스트 완료
- [x] 오류 없음 확인

---

## 🚀 사용 방법

### CLI 실행
```bash
cd ~/AI\ Agent
source aicoprof_env/bin/activate
python src/orchestrator/ai_orchestrator.py
```

### Streamlit 실행
```bash
cd ~/AI\ Agent
source aicoprof_env/bin/activate
streamlit run src/app.py --server.fileWatcherType none
```

---

**수정 완료일**: 2026년 6월 1일  
**검증 상태**: 모든 항목 ✅ 통과
