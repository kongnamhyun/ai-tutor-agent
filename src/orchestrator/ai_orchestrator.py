"""
AI Orchestrator - 인공지능학과 AI Tutor 다중 에이전트 조율 엔진

역할:
1. 사용자 질문 의도 분석
2. RAG 검색 / 일반 구현 조언 / 퀴즈 생성 / 채점 / 학습 전략 / 피드백 라우팅
3. 학습자별 대화 기록, 퀴즈 기록, 최근 학습 주제 관리
4. 모호한 질문에 대해 선택지 기반 clarification 제공
5. 후속 질문에서 최근 학습 주제를 검색어에 반영

중요 설계:
- 정답 제출 / clarification 선택 / 새 질문은 LLM보다 먼저 상태 기반으로 처리한다.
- 수업자료 기반 설명과 일반 구현 조언을 분리한다.
- clarification 응답만 한 경우에는 최근 학습 주제로 저장하지 않는다.
"""

import os
import sys
import re
import json
import warnings
import logging

try:
    import readline  # noqa: F401
except ImportError:
    readline = None


# ──────────────────────────────────────────────
# 0. 경고 로그 설정
# ──────────────────────────────────────────────

SHOW_LIBRARY_WARNINGS = False

if not SHOW_LIBRARY_WARNINGS:
    warnings.filterwarnings("ignore")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("langchain").setLevel(logging.ERROR)
    logging.getLogger("langgraph").setLevel(logging.ERROR)
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


# 현재 파일 위치:
# /home/a202192019/AI Agent/src/orchestrator/ai_orchestrator.py
# src 폴더를 Python path에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from typing import TypedDict, Sequence, Optional, Any, Dict, List
from enum import Enum

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import (
    DEV_MODE,
    debug_print,
    LLM_MODEL,
    LLM_TEMPERATURE,
    USER_DB_PATH,
)

from tools.search_tools import (
    search_course_info,
    search_course_material,
    search_school_policy,
    search_subject_material,
    search_by_subject,
    extract_subject_from_query,
)

from tools.quiz_tools import (
    generate_quiz,
    create_quiz,
    grade_quiz_answer,
)

from utils.user_manager import UserManager
from utils.concept_mapper import recommend_study_order, get_concept_summary


llm = ChatOllama(model=LLM_MODEL, temperature=LLM_TEMPERATURE)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Enum / State
# ═══════════════════════════════════════════════════════════════════════════

class Intent(str, Enum):
    SEARCH = "SEARCH"
    COURSE_SEARCH = "COURSE_SEARCH"
    GENERAL_HELP = "GENERAL_HELP"
    POLICY_SEARCH = "POLICY_SEARCH"
    QUIZ_GENERATION = "QUIZ"
    QUIZ_GRADING = "GRADING"
    LEARNING_PATH = "LEARNING"
    PROFILE_QUERY = "PROFILE"
    DIAGNOSIS = "DIAGNOSIS"
    FEEDBACK = "FEEDBACK"


class AgentType(str, Enum):
    DIAGNOSTIC = "DIAGNOSTIC"
    LEARNER_MODEL = "LEARNER_MODEL"
    TEACHING_STRATEGY = "TEACHING_STRATEGY"
    FEEDBACK = "FEEDBACK"


class OrchestratorState(TypedDict):
    user_input: str
    intent: Optional[Intent]
    intent_info: Optional[Dict[str, Any]]
    agent_type: Optional[AgentType]
    tools_to_use: List[str]
    messages: Sequence[Any]
    search_results: Optional[str]
    user_profile: Optional[dict]
    agent_response: Optional[str]
    final_response: Optional[str]
    error_message: Optional[str]
    clarification_response: Optional[str]

    user_manager: Optional[Any]
    student_id: Optional[str]
    weak_topics_list: Optional[List[dict]]

    quiz_metadata: Optional[Any]
    last_quiz: Optional[Any]
    last_quiz_topic: Optional[str]
    grading_result: Optional[Dict[str, Any]]
    last_learning_topic: Optional[str]


# ═══════════════════════════════════════════════════════════════════════════
# 2. Helper
# ═══════════════════════════════════════════════════════════════════════════

def _safe_extract_json(text: str) -> Optional[dict]:
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _is_quiz_answer_submission(user_input: str) -> bool:
    """
    단일/다중 정답 제출을 모두 True로 처리합니다.

    True:
    - 2
    - 2번
    - 정답은 2
    - 1 3 2
    - 1번 3번 2번
    - 1,3,2
    - 132
    - 233
    """
    text = user_input.strip()

    if re.match(r"^(정답은\s*)?[1-4](번)?$", text):
        return True

    cleaned = text.replace("정답은", "").replace("정답", "")
    cleaned = cleaned.replace("번", " ")
    cleaned = re.sub(r"[,/|]+", " ", cleaned).strip()

    if not cleaned:
        return False

    tokens = cleaned.split()

    if len(tokens) > 1:
        return all(token in ["1", "2", "3", "4"] for token in tokens)

    compact = re.sub(r"\s+", "", cleaned)

    if len(compact) > 1 and compact.isdigit():
        return all(ch in ["1", "2", "3", "4"] for ch in compact)

    return False


def _is_answer_submission(user_input: str) -> bool:
    return _is_quiz_answer_submission(user_input)


def _looks_like_learning_strategy_request(user_input: str) -> bool:
    text = user_input.strip()

    learning_words = [
        "공부 순서",
        "순서",
        "추천",
        "오늘 공부",
        "학습 전략",
        "공부 뭐부터",
        "어떻게 공부",
        "복습",
    ]

    return any(word in text for word in learning_words)


def _looks_like_review_quiz_request(user_input: str) -> bool:
    """
    사용자가 '복습 퀴즈/오답 퀴즈/취약 주제 문제'처럼 말하면
    명시 주제가 없어도 퀴즈 생성 intent로 보정하기 위한 감지 함수입니다.
    실제 주제 선택은 select_tools()에서 weak_topics_list를 보고 결정합니다.
    """
    text = user_input.replace(" ", "").strip()

    review_quiz_keywords = [
        "복습퀴즈",
        "복습문제",
        "취약주제퀴즈",
        "취약주제문제",
        "취약퀴즈",
        "취약문제",
        "틀린주제퀴즈",
        "틀린주제문제",
        "틀린문제",
        "오답퀴즈",
        "오답문제",
    ]

    return any(keyword in text for keyword in review_quiz_keywords)


def _looks_like_general_implementation_help(user_input: str) -> bool:
    """
    수업자료 검색보다 일반 구현 조언이 더 자연스러운 요청인지 판단합니다.
    특정 로봇팔 질문만을 위한 규칙이 아니라, 실무 구현/설계형 질문 전체를 분리하기 위한 넓은 라우팅입니다.
    """
    text = user_input.strip()

    if _is_answer_submission(text):
        return False

    if any(word in text for word in ["퀴즈", "문제", "채점", "정답"]):
        return False

    if extract_subject_from_query(text):
        return False

    implementation_words = [
        "구현",
        "만들",
        "하려고",
        "하고 싶은데",
        "어떻게 해야",
        "어떻게 하면",
        "설계",
        "연결",
        "제어",
        "자동화",
        "시스템",
        "프로젝트",
        "로봇",
        "센서",
        "카메라",
        "박스",
        "물건",
        "집어서",
        "넣기",
    ]

    return any(word in text for word in implementation_words)


def _fallback_intent_info(user_input: str) -> Dict[str, Any]:
    subject = extract_subject_from_query(user_input)

    if _is_answer_submission(user_input):
        intent = "GRADING"
        topic = None
        topic_source = "none"

    elif _looks_like_review_quiz_request(user_input):
        intent = "QUIZ"
        topic = None
        topic_source = "none"

    elif subject:
        intent = "COURSE_SEARCH"
        topic = subject
        topic_source = "explicit"

    elif _looks_like_general_implementation_help(user_input):
        intent = "GENERAL_HELP"
        topic = None
        topic_source = "none"

    else:
        intent = "SEARCH"
        topic = None
        topic_source = "none"

    return {
        "intent": intent,
        "reason": "fallback rule",
        "subject": subject,
        "topic": topic,
        "topic_source": topic_source,
        "requested_topic": None,
        "actual_topic": None,
        "feedback_type": None,
        "use_previous_topic": False,
        "use_previous_quiz_topic": False,
        "needs_clarification": False,
        "clarification_question": None,
        "clarification_options": [],
    }


def _format_clarification_response(intent_info: Dict[str, Any]) -> str:
    question = intent_info.get("clarification_question")
    options = intent_info.get("clarification_options") or []

    if not question:
        question = "어떤 방식으로 도와드릴까요?"

    response = f"{question}\n"

    if options:
        response += "\n"

        for idx, option in enumerate(options, start=1):
            response += f"{idx}. {option}\n"

        response += "\n원하는 번호를 입력해 주세요."

    else:
        response += "\n조금 더 구체적으로 말씀해 주세요."

    return response.strip()


def _get_quiz_topic_from_metadata(quiz_metadata: Optional[Any]) -> Optional[str]:
    if not quiz_metadata:
        return None

    if isinstance(quiz_metadata, dict):
        return quiz_metadata.get("topic")

    if isinstance(quiz_metadata, list) and quiz_metadata:
        first_quiz = quiz_metadata[0]

        if isinstance(first_quiz, dict):
            return first_quiz.get("topic")

    return None


def _has_valid_quiz_answer_metadata(quiz_metadata: Optional[Any]) -> bool:
    if not quiz_metadata:
        return False

    if isinstance(quiz_metadata, dict):
        return "answer" in quiz_metadata and "question" in quiz_metadata

    if isinstance(quiz_metadata, list) and quiz_metadata:
        return all(
            isinstance(item, dict) and "answer" in item and "question" in item
            for item in quiz_metadata
        )

    return False


# ═══════════════════════════════════════════════════════════════════════════
# 3. Intent 분류
# ═══════════════════════════════════════════════════════════════════════════

def classify_intent_info(
    user_input: str,
    last_learning_topic: Optional[str] = None,
    last_quiz_topic: Optional[str] = None,
) -> Dict[str, Any]:
    """
    사용자 자연어 의도는 LLM JSON 분류를 우선 사용합니다.
    단, 정답 제출 / 일반 구현 조언 / 학습 전략 요청처럼 안정적으로 보정 가능한 부분은 후처리합니다.
    """
    if _is_answer_submission(user_input):
        return {
            "intent": "GRADING",
            "reason": "정답 번호 단독 제출",
            "subject": None,
            "topic": None,
            "topic_source": "none",
            "requested_topic": None,
            "actual_topic": None,
            "feedback_type": None,
            "use_previous_topic": False,
            "use_previous_quiz_topic": False,
            "needs_clarification": False,
            "clarification_question": None,
            "clarification_options": [],
        }

    normalized_input = user_input.strip().lower()

    # 학습 통계 조회는 사용자가 "내" 기록을 명확히 요청한 경우에만 shortcut으로 처리합니다.
    # "통계" 단독 입력은 수학/기계학습 개념 질문일 수 있으므로 여기서 강제 분류하지 않고,
    # 아래 LLM intent 분류 흐름에 맡깁니다.
    if normalized_input in [
        "내 통계",
        "학습 통계",
        "나의 학습 통계",
        "내 학습 통계",
        "내 학습 기록",
        "나의 학습 기록",
        "내 퀴즈 기록",
        "내 취약 주제",
        "나의 취약 주제",
    ]:
        return {
            "intent": "PROFILE",
            "reason": "사용자 본인의 학습 기록 조회",
            "subject": None,
            "topic": None,
            "topic_source": "none",
            "requested_topic": None,
            "actual_topic": None,
            "feedback_type": None,
            "use_previous_topic": False,
            "use_previous_quiz_topic": False,
            "needs_clarification": False,
            "clarification_question": None,
            "clarification_options": [],
        }

    # 복습/오답/취약 주제 기반 퀴즈 요청은 LLM이 COURSE_SEARCH로 오분류하기 쉬우므로
    # 상태 기반으로 QUIZ intent를 먼저 확정합니다.
    # 실제 quiz topic은 select_tools()에서 weak_topics_list를 우선 사용해 결정합니다.
    if _looks_like_review_quiz_request(user_input):
        return {
            "intent": "QUIZ",
            "reason": "복습/오답/취약 주제 기반 퀴즈 요청",
            "subject": None,
            "topic": None,
            "topic_source": "none",
            "requested_topic": None,
            "actual_topic": None,
            "feedback_type": None,
            "use_previous_topic": False,
            "use_previous_quiz_topic": False,
            "needs_clarification": False,
            "clarification_question": None,
            "clarification_options": [],
        }

    detected_subject = extract_subject_from_query(user_input)
    subject_hint = f"감지된 과목명: {detected_subject}" if detected_subject else "감지된 과목명 없음"
    last_learning_hint = last_learning_topic or "없음"
    last_quiz_hint = last_quiz_topic or "없음"

    prompt = f"""
너는 인공지능학과 AI Tutor 시스템의 의도 분석기다.
사용자 입력을 읽고 반드시 JSON으로만 답해라.

너의 역할은 단어 매칭이 아니라, 사용자의 의미를 구조화하는 것이다.

[현재 대화 맥락]
- 최근 학습 주제: {last_learning_hint}
- 직전 퀴즈 주제: {last_quiz_hint}
- {subject_hint}

[의도 intent 목록]
- COURSE_SEARCH: 수업 내용 설명, 개념 설명, 시험 대비 요약, 강의자료 정리, 과목 기반 질문
- GENERAL_HELP: 수업자료 검색이 아닌 일반 구현 조언, 프로젝트 구현 방법, 시스템 설계, 실무적인 문제 해결 조언
- POLICY_SEARCH: 졸업요건, 학칙, 교육과정, 이수학점, 학교 규정
- QUIZ: 사용자가 퀴즈, 문제, 객관식을 만들어 달라고 요청. "복습 퀴즈", "오답 퀴즈", "취약 주제 문제"도 QUIZ로 분류
- GRADING: 사용자가 정답 번호만 제출하거나 채점을 요청
- LEARNING: 공부 순서, 학습 경로, 시험 전략 추천
- DIAGNOSIS: 약점 진단, 수준 분석
- FEEDBACK: 이전 답변에 대한 불만, 수정 요청, 결과 불일치 지적
- PROFILE: 사용자가 자신의 학습 기록, 나의 학습 통계, 내 퀴즈 기록, 평균 정확도, 취약 주제, 학습 이력을 조회하는 경우
- SEARCH: 기타 일반 질문

[topic_source 규칙]
topic_source는 아래 중 하나만 사용한다.

1. "explicit"
- 사용자가 문장 안에서 독립적인 학습 주제를 직접 말한 경우
- 예: "RAG 관련 퀴즈 내줘"라면 topic="RAG", topic_source="explicit"
- 예: "VAE와 GAN 문제 내줘"라면 topic="VAE와 GAN", topic_source="explicit"
- 예: "역전파 설명해줘"라면 topic="역전파", topic_source="explicit"

2. "previous_learning"
- 사용자가 최근 학습 주제를 이어서 더 자세히 묻는 경우
- 사용자가 구체적인 새 주제를 말하지 않고, 직전 학습 내용의 세부 요소를 묻는 경우
- 예: 최근 학습 주제가 "RAG"이고 사용자가 "로더, 스플릿터 등등 세세한 단계별로 알려줘"라고 하면
  topic=null, topic_source="previous_learning"
- 예: "관련 퀴즈 내줘", "방금 내용으로 문제 내줘"도 previous_learning이다.

3. "previous_quiz"
- 사용자가 구체적인 주제를 말하지 않고, 직전 퀴즈를 이어달라고 하는 경우
- 예: "다른 문제 더 만들어줘"
- 예: "하나 더 내줘"
- 예: "문제 여러개 만들어줘"
- 이때 topic은 null로 둔다.

4. "none"
- 주제 판단이 어렵거나 이전 맥락을 쓰면 안 되는 경우

[중요한 우선순위]
- 사용자가 명시적인 새 topic을 말한 경우 topic_source는 반드시 "explicit"이다.
- topic_source가 "explicit"이면 use_previous_topic=false, use_previous_quiz_topic=false다.
- 명시 topic이 없고 최근 학습 주제의 세부사항을 묻는 경우 previous_learning을 사용한다.
- 직전 퀴즈 주제가 있고 "문제 여러개 만들어줘", "다른 문제 내줘"처럼 말하면 previous_quiz를 사용한다.
- 실무 구현 방법, 프로젝트 구현 조언, 시스템 설계 방법을 묻는 질문은 GENERAL_HELP로 분류한다.
- 충분히 답변 가능한 구현 방법 질문에는 불필요하게 clarification을 하지 않는다.
- clarification은 "도와줘", "뭐 해야 돼?", "이거 해줘"처럼 목적이 거의 없는 경우에만 사용한다.

[PROFILE 분류 주의]
- "통계" 단독 입력은 PROFILE로 분류하지 않는다.
- "통계"는 수학/기계학습/데이터 분석의 개념 질문일 수 있으므로 COURSE_SEARCH 또는 SEARCH로 분류한다.
- PROFILE은 "내 통계", "나의 학습 통계", "내 학습 기록", "내 퀴즈 기록", "내 취약 주제"처럼 사용자 본인의 기록을 명확히 요청할 때만 사용한다.

[feedback_type 규칙]
intent가 FEEDBACK이면 feedback_type을 아래 중 하나로 분류한다.
- "topic_mismatch": 사용자가 요청한 주제와 실제 응답/퀴즈 주제가 다르다고 지적
- "wrong_intent": 사용자가 설명을 원했는데 퀴즈를 냈거나, 퀴즈를 원했는데 설명한 경우
- "quiz_result_question": 사용자가 정답/오답/찍어서 맞힘 여부를 질문
- "answer_quality": 답변이 부정확하거나 부족하다고 지적
- "general_feedback": 그 외 일반 피드백

[clarification 규칙]
사용자의 목적이 애매하거나 여러 실행 방향이 가능하면 needs_clarification=true로 둔다.
이때 clarification_question과 clarification_options를 제공한다.
단, 이미 명확히 처리 가능한 질문이면 불필요하게 되묻지 않는다.

예시:
- "오늘 공부 뭐부터 하면 좋을까?"
  → 학습 기준이 명확하지 않다면 needs_clarification=true
  → clarification_question="어떤 기준으로 공부 순서를 추천해드릴까요?"
  → clarification_options=[
      "최근 공부한 주제 이어서 복습하기",
      "퀴즈에서 틀린 주제부터 복습하기",
      "시험 대비용 핵심 개념부터 보기",
      "특정 과목을 직접 선택하기"
    ]

- "도와줘"
  → 너무 포괄적이므로 needs_clarification=true
  → clarification_question="어떤 방식으로 도와드릴까요?"
  → clarification_options=[
      "수업 개념 설명",
      "퀴즈 생성",
      "학습 전략 추천",
      "학교 규정/졸업요건 확인"
    ]

[사용자 입력]
{user_input}

[출력 JSON 형식]
{{
  "intent": "COURSE_SEARCH",
  "reason": "분류 이유",
  "subject": "감지된 과목명 또는 null",
  "topic": "핵심 주제 또는 null",
  "topic_source": "explicit",
  "requested_topic": "사용자가 요청한 주제 또는 null",
  "actual_topic": "사용자가 문제 삼은 실제 응답 주제 또는 null",
  "feedback_type": null,
  "use_previous_topic": false,
  "use_previous_quiz_topic": false,
  "needs_clarification": false,
  "clarification_question": null,
  "clarification_options": []
}}
"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        parsed = _safe_extract_json(response.content)

        if not parsed:
            return _fallback_intent_info(user_input)

        parsed.setdefault("intent", "SEARCH")
        parsed.setdefault("reason", "")
        parsed.setdefault("subject", detected_subject)
        parsed.setdefault("topic", None)
        parsed.setdefault("topic_source", "none")
        parsed.setdefault("requested_topic", None)
        parsed.setdefault("actual_topic", None)
        parsed.setdefault("feedback_type", None)
        parsed.setdefault("use_previous_topic", False)
        parsed.setdefault("use_previous_quiz_topic", False)
        parsed.setdefault("needs_clarification", False)
        parsed.setdefault("clarification_question", None)
        parsed.setdefault("clarification_options", [])

        # 정답 제출이 아닌데 GRADING으로 잘못 분류되면 FEEDBACK으로 보정
        if parsed.get("intent") in ["GRADING", "QUIZ_GRADING"] and not _is_answer_submission(user_input):
            parsed["intent"] = "FEEDBACK"
            parsed["feedback_type"] = parsed.get("feedback_type") or "quiz_result_question"
            parsed["reason"] = "정답 번호 단독 제출이 아니므로 피드백/질문으로 처리"

        # 일반 구현 조언형 질문은 RAG 검색이 아니라 GENERAL_HELP로 보정
        if _looks_like_general_implementation_help(user_input):
            parsed["intent"] = "GENERAL_HELP"
            parsed["topic_source"] = "none"
            parsed["use_previous_topic"] = False
            parsed["use_previous_quiz_topic"] = False
            parsed["needs_clarification"] = False
            parsed["reason"] = "실무 구현/설계 조언 요청이므로 GENERAL_HELP로 보정"

        # 공부 순서/추천 요청은 DIAGNOSIS가 아니라 LEARNING으로 보정
        if parsed.get("intent") == "DIAGNOSIS" and _looks_like_learning_strategy_request(user_input):
            parsed["intent"] = "LEARNING"
            parsed["reason"] = "취약 주제를 기준으로 한 학습 순서 추천 요청이므로 LEARNING으로 보정"

        # LEARNING 인텐트에서 과목명 감지 또는 취약/복습 키워드가 있으면
        # clarification 불필요 → 바로 전략 추천으로 진행
        if parsed.get("intent") == "LEARNING":
            if detected_subject or any(
                word in user_input
                for word in ["취약", "틀린", "오답", "복습"]
            ):
                parsed["needs_clarification"] = False
                parsed["clarification_question"] = None
                parsed["clarification_options"] = []

        if parsed.get("topic_source") == "explicit" and parsed.get("topic"):
            parsed["use_previous_topic"] = False
            parsed["use_previous_quiz_topic"] = False

        if parsed.get("topic_source") == "previous_learning":
            parsed["topic"] = None
            parsed["use_previous_topic"] = True
            parsed["use_previous_quiz_topic"] = False

        if parsed.get("topic_source") == "previous_quiz":
            parsed["topic"] = None
            parsed["use_previous_topic"] = False
            parsed["use_previous_quiz_topic"] = True

        return parsed

    except Exception:
        return _fallback_intent_info(user_input)


def _intent_from_info(intent_info: Dict[str, Any]) -> Intent:
    intent_text = str(intent_info.get("intent", "SEARCH")).strip()

    intent_map = {
        "SEARCH": Intent.SEARCH,
        "COURSE_SEARCH": Intent.COURSE_SEARCH,
        "GENERAL_HELP": Intent.GENERAL_HELP,
        "POLICY_SEARCH": Intent.POLICY_SEARCH,
        "QUIZ": Intent.QUIZ_GENERATION,
        "QUIZ_GENERATION": Intent.QUIZ_GENERATION,
        "GRADING": Intent.QUIZ_GRADING,
        "QUIZ_GRADING": Intent.QUIZ_GRADING,
        "LEARNING": Intent.LEARNING_PATH,
        "LEARNING_PATH": Intent.LEARNING_PATH,
        "PROFILE": Intent.PROFILE_QUERY,
        "PROFILE_QUERY": Intent.PROFILE_QUERY,
        "DIAGNOSIS": Intent.DIAGNOSIS,
        "FEEDBACK": Intent.FEEDBACK,
    }

    return intent_map.get(intent_text, Intent.SEARCH)


def select_agent_type(intent: Intent) -> Optional[AgentType]:
    intent_to_agent = {
        Intent.LEARNING_PATH: AgentType.TEACHING_STRATEGY,
        Intent.PROFILE_QUERY: AgentType.LEARNER_MODEL,
        Intent.DIAGNOSIS: AgentType.DIAGNOSTIC,
        Intent.FEEDBACK: AgentType.FEEDBACK,
        Intent.SEARCH: None,
        Intent.COURSE_SEARCH: None,
        Intent.GENERAL_HELP: None,
        Intent.POLICY_SEARCH: None,
        Intent.QUIZ_GENERATION: None,
        Intent.QUIZ_GRADING: None,
    }

    return intent_to_agent.get(intent)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Graph 노드
# ═══════════════════════════════════════════════════════════════════════════

def route_intent(state: OrchestratorState) -> OrchestratorState:
    debug_print("\n📍 [Orchestrator] 사용자 입력 분석 중...")

    last_quiz = state.get("last_quiz")
    last_quiz_topic = (
        state.get("last_quiz_topic")
        or _get_quiz_topic_from_metadata(last_quiz)
    )

    intent_info = classify_intent_info(
        user_input=state["user_input"],
        last_learning_topic=state.get("last_learning_topic"),
        last_quiz_topic=last_quiz_topic,
    )

    intent = _intent_from_info(intent_info)

    state["intent_info"] = intent_info
    state["intent"] = intent
    state["agent_type"] = select_agent_type(intent)

    debug_print(
        f"🧠 [Intent LLM] intent={intent.value}, "
        f"reason={intent_info.get('reason')}, "
        f"subject={intent_info.get('subject')}, "
        f"topic={intent_info.get('topic')}, "
        f"topic_source={intent_info.get('topic_source')}, "
        f"needs_clarification={intent_info.get('needs_clarification')}"
    )

    debug_print(f"✅ Intent 분류 완료: {intent.value}")

    if state.get("user_manager") and state.get("student_id"):
        try:
            weak_topics = state["user_manager"].get_weak_topics(
                state["student_id"],
                threshold=50.0,
            )

            state["weak_topics_list"] = weak_topics

            if weak_topics:
                topic_names = [topic["topic"] for topic in weak_topics[:3]]
                debug_print(f"📊 현재 취약 주제: {', '.join(topic_names)}")

        except Exception as e:
            debug_print(f"⚠️ 취약 주제 로드 실패: {str(e)}")
            state["weak_topics_list"] = []

    return state


def _get_subject_from_state(state: OrchestratorState) -> Optional[str]:
    intent_info = state.get("intent_info") or {}
    subject = intent_info.get("subject")

    if subject and subject != "null":
        normalized_subject = extract_subject_from_query(str(subject))

        if normalized_subject:
            return normalized_subject

    detected_subject = extract_subject_from_query(state["user_input"])

    if detected_subject:
        return detected_subject

    last_topic = state.get("last_learning_topic")

    if last_topic:
        detected_from_last = extract_subject_from_query(last_topic)

        if detected_from_last:
            return detected_from_last

    return None


def select_tools(state: OrchestratorState) -> OrchestratorState:
    debug_print("📍 [Orchestrator] 필요한 Tools 선택 중...")

    tools_map = {
        Intent.SEARCH: ["search_course_info"],
        Intent.COURSE_SEARCH: ["search_course_material"],
        Intent.GENERAL_HELP: [],
        Intent.POLICY_SEARCH: ["search_school_policy"],
        Intent.QUIZ_GENERATION: ["generate_quiz"],
        Intent.QUIZ_GRADING: [],
        Intent.LEARNING_PATH: [],
        Intent.PROFILE_QUERY: [],
        Intent.DIAGNOSIS: [],
        Intent.FEEDBACK: [],
    }

    state["tools_to_use"] = tools_map.get(state["intent"], ["search_course_info"])

    if state["intent"] == Intent.COURSE_SEARCH:
        subject = _get_subject_from_state(state)

        if subject:
            debug_print(f"🎯 [Tool 선택] 과목명 감지: {subject}")
            state["tools_to_use"] = ["search_subject_material"]

    if state["intent"] == Intent.QUIZ_GENERATION:
        intent_info = state.get("intent_info") or {}
        user_input_raw = state.get("user_input", "")
        is_review_quiz = _looks_like_review_quiz_request(user_input_raw)

        topic = intent_info.get("topic")
        topic_source = intent_info.get("topic_source", "none")
        subject = intent_info.get("subject")

        last_topic = state.get("last_learning_topic")
        last_quiz = state.get("last_quiz")
        last_quiz_topic = (
            state.get("last_quiz_topic")
            or _get_quiz_topic_from_metadata(last_quiz)
        )

        if isinstance(topic, str):
            topic = topic.strip()

        if isinstance(subject, str):
            subject = subject.strip()

        normalized_subject = None

        if subject and subject != "null":
            normalized_subject = extract_subject_from_query(subject)

        if not normalized_subject:
            normalized_subject = extract_subject_from_query(state["user_input"])

        selected_topic = None
        selected_reason = None

        if is_review_quiz and state.get("weak_topics_list"):
            selected_topic = state["weak_topics_list"][0]["topic"]
            selected_reason = "복습 퀴즈 - 취약 주제 자동 선택"

        elif normalized_subject:
            selected_topic = normalized_subject
            selected_reason = "명시 과목"

        elif topic_source == "explicit" and topic:
            selected_topic = topic
            selected_reason = "명시 주제"

        elif topic_source == "previous_quiz" and last_quiz_topic:
            selected_topic = last_quiz_topic
            selected_reason = "직전 퀴즈 주제"

        elif topic_source == "previous_learning" and last_topic:
            selected_topic = last_topic
            selected_reason = "최근 학습 주제"

        elif topic:
            selected_topic = topic
            selected_reason = "LLM 추출 주제"

        elif last_quiz_topic:
            selected_topic = last_quiz_topic
            selected_reason = "최근 퀴즈 주제"

        elif state.get("weak_topics_list"):
            selected_topic = state["weak_topics_list"][0]["topic"]
            selected_reason = "취약 주제"

        if selected_topic:
            debug_print(f"🎯 [퀴즈 주제 결정] {selected_reason}: '{selected_topic}'")
            state["user_input"] = f"{state['user_input']} ({selected_topic})"
        else:
            debug_print("🎯 [퀴즈 주제 결정] 명확한 주제를 찾지 못했습니다.")

    debug_print(f"✅ Tools 선택 완료: {state['tools_to_use']}")

    return state


def route_to_agent_or_tools(state: OrchestratorState) -> str:
    intent_info = state.get("intent_info") or {}

    if intent_info.get("needs_clarification"):
        debug_print("❓ → Clarification 라우팅: 사용자에게 선택지 제시")
        return "call_tools"

    if state["agent_type"] is not None:
        debug_print(f"🤖 → Sub-Agent 라우팅: {state['agent_type'].value}")
        return "call_sub_agent"

    debug_print("🛠️ → Tool 직접 호출 라우팅")

    return "call_tools"


# ═══════════════════════════════════════════════════════════════════════════
# 5. 검색 / 일반 답변 / 퀴즈 실행
# ═══════════════════════════════════════════════════════════════════════════

def _remove_subject_from_query(user_input: str, subject: str) -> str:
    cleaned = re.sub(
        re.escape(subject),
        "",
        user_input,
        flags=re.IGNORECASE,
    ).strip()

    if not cleaned or len(cleaned.replace(" ", "")) <= 4:
        return f"{subject} 과목 소개 강의 개요 수업 내용"

    return cleaned


def _build_contextual_search_query(state: OrchestratorState) -> str:
    user_input = state.get("user_input", "").strip()
    last_topic = state.get("last_learning_topic")
    intent_info = state.get("intent_info") or {}

    topic = intent_info.get("topic")
    topic_source = intent_info.get("topic_source")

    def merge_topic_and_query(base_topic: Optional[str], query: str) -> str:
        if not base_topic:
            return query

        normalized_topic = str(base_topic).strip()
        normalized_query = query.strip()

        if not normalized_topic:
            return normalized_query

        if normalized_topic.lower() in normalized_query.lower():
            return normalized_query

        return f"{normalized_topic} {normalized_query}"

    if topic_source == "previous_learning" and last_topic:
        return merge_topic_and_query(last_topic, user_input)

    if topic_source == "previous_quiz" and last_topic:
        return merge_topic_and_query(last_topic, user_input)

    if topic_source == "explicit" and topic:
        return merge_topic_and_query(topic, user_input)

    if last_topic:
        return merge_topic_and_query(last_topic, user_input)

    return user_input


def _generate_answer_from_retrieved_context(
    state: OrchestratorState,
    context: str,
    subject: Optional[str] = None,
) -> str:
    subject_text = f"'{subject}' 과목 자료" if subject else "검색된 자료"

    system_prompt = f"""
당신은 인공지능학과 학생을 위한 친절한 AI Tutor입니다.
반드시 한국어로 답변하세요.

[답변 규칙]
1. 먼저 검색된 {subject_text}에서 확인되는 내용을 우선 사용하세요.
2. 검색된 자료에 Document Loader, Text Splitter, Embedding, Vector Store, Retriever, Retrieval, Augmentation, Generation,
   Prompt, LLM 관련 내용이 있으면 RAG 파이프라인 흐름으로 연결해서 설명하세요.
3. 사용자가 "단계별", "세세하게", "로더", "스플릿터" 같은 세부 흐름을 물으면
   가능한 한 Document Loader → Text Splitter → Embedding → Vector Store → Retriever → Prompt Augmentation → LLM Generation 순서로 설명하세요.
4. 수업자료에서 직접 확인되지 않는 경우에는
   "수업자료에서는 직접 확인되지 않습니다"라고 자연스럽게 말하세요.
5. 단, 사용자가 인공지능/머신러닝/딥러닝 개념 설명을 요청한 경우에는
   일반적인 AI 지식을 바탕으로 보충 설명을 제공할 수 있습니다.
6. 보충 설명을 할 때는 "일반 개념으로 설명하면"이라고 구분하세요.
7. 수업자료 기반 내용과 일반 지식 기반 내용을 섞어서 단정하지 마세요.
8. 졸업요건, 학칙, 이수학점, 평가 기준, 시험 범위, 과제 조건은
   자료에서 확인되지 않으면 임의로 답하지 마세요.
9. 초보자도 이해할 수 있도록 개념 → 구조/원리 → 예시 → 정리 순서로 답변하세요.
10. 불필요하게 퀴즈 형식으로 답하지 마세요.
11. 마지막에는 참고한 자료 출처 또는 수업자료 직접 근거 여부를 간단히 표시하세요.
"""

    user_prompt = f"""
[사용자 질문]
{state["user_input"]}

[최근 학습 주제]
{state.get("last_learning_topic")}

[검색된 자료]
{context}

위 자료와 최근 학습 맥락을 바탕으로 답변하세요.
"""

    try:
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

        return response.content

    except Exception as e:
        return f"⚠️ 답변 정리 중 오류가 발생했습니다: {str(e)}"


def _generate_general_help_answer(state: OrchestratorState) -> str:
    system_prompt = """
당신은 인공지능학과 학생을 위한 실무형 AI Tutor입니다.
반드시 한국어로 답변하세요.

[역할]
- 수업자료 검색이 아니라, 사용자의 실무 구현/설계/프로젝트 질문에 대해 실행 가능한 방향을 제시합니다.
- 모르는 세부 장비나 환경은 단정하지 말고, 필요한 확인 항목을 먼저 정리합니다.
- 답변은 목표 정의 → 필요한 구성요소 → 구현 절차 → 주의점 → 다음 실험 순서로 정리합니다.
- 특정 제품이나 장비 스펙은 사용자가 제공하지 않으면 가정이라고 표시합니다.
- 불필요하게 퀴즈나 학습 진단으로 답하지 마세요.
"""

    user_prompt = f"""
[사용자 질문]
{state["user_input"]}

위 질문에 대해 일반 구현 조언 관점에서 답변하세요.
"""

    try:
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return response.content

    except Exception as e:
        return f"⚠️ 일반 조언 답변 생성 중 오류가 발생했습니다: {str(e)}"


def call_tools_directly(state: OrchestratorState) -> OrchestratorState:
    debug_print("📍 [Tool/LLM 실행] 답변 생성 중...")

    intent_info = state.get("intent_info") or {}

    if intent_info.get("needs_clarification"):
        clarification_response = _format_clarification_response(intent_info)
        state["search_results"] = clarification_response
        state["clarification_response"] = clarification_response
        debug_print("✅ Clarification 선택지 생성 완료")
        return state

    if state["intent"] == Intent.GENERAL_HELP:
        final_answer = _generate_general_help_answer(state)
        state["search_results"] = final_answer
        debug_print("✅ 일반 구현/설계 조언 생성 완료")
        return state

    if state["intent"] == Intent.QUIZ_GENERATION:
        return _handle_quiz_generation(state)

    if state["intent"] == Intent.QUIZ_GRADING:
        return _handle_quiz_grading(state)

    if state["intent"] == Intent.COURSE_SEARCH:
        subject = _get_subject_from_state(state)

        if subject:
            query = _remove_subject_from_query(state["user_input"], subject)

            debug_print(f"🎯 [과목 필터 검색] 감지된 과목: {subject}")
            debug_print(f"🔍 [과목 필터 검색] 검색어: {query}")

            retrieved_context = search_by_subject(
                query=query,
                subject=subject,
                k=15,
            )

            final_answer = _generate_answer_from_retrieved_context(
                state=state,
                context=retrieved_context,
                subject=subject,
            )

            state["search_results"] = final_answer
            debug_print("✅ 과목 필터 검색 및 답변 생성 완료")
            return state

        query = _build_contextual_search_query(state)

        debug_print("🔍 [전체 수업자료 검색] 과목명 없음")
        debug_print(f"🔍 [전체 수업자료 검색] 맥락 반영 검색어: {query}")

        try:
            retrieved_context = search_course_material.invoke({"query": query})
        except Exception as e:
            state["search_results"] = f"⚠️ 수업자료 검색 중 오류가 발생했습니다: {str(e)}"
            return state

        final_answer = _generate_answer_from_retrieved_context(
            state=state,
            context=retrieved_context,
            subject=None,
        )

        state["search_results"] = final_answer
        debug_print("✅ 전체 수업자료 검색 및 답변 생성 완료")
        return state

    if state["intent"] == Intent.POLICY_SEARCH:
        query = state["user_input"]

        debug_print("🔍 [학교 규정 검색]")
        debug_print(f"🔍 [학교 규정 검색] 검색어: {query}")

        try:
            retrieved_context = search_school_policy.invoke({"query": query})
        except Exception as e:
            state["search_results"] = f"⚠️ 학교 규정 검색 중 오류가 발생했습니다: {str(e)}"
            return state

        final_answer = _generate_answer_from_retrieved_context(
            state=state,
            context=retrieved_context,
            subject="학교 규정/교육과정",
        )

        state["search_results"] = final_answer
        debug_print("✅ 학교 규정 검색 및 답변 생성 완료")
        return state

    available_tools = {
        "search_course_info": search_course_info,
        "search_course_material": search_course_material,
        "search_school_policy": search_school_policy,
        "search_subject_material": search_subject_material,
        "generate_quiz": generate_quiz,
    }

    tools_for_agent = [
        available_tools[name]
        for name in state["tools_to_use"]
        if name in available_tools
    ]

    if not tools_for_agent:
        state["search_results"] = "사용할 수 있는 검색 도구가 없습니다."
        return state

    system_prompt = _generate_dynamic_system_prompt(state)

    try:
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        agent = create_react_agent(
            llm,
            tools=tools_for_agent,
            prompt=prompt_template,
        )

        response = agent.invoke({"messages": state["messages"]})
        state["search_results"] = response["messages"][-1].content

    except Exception as e:
        state["search_results"] = f"⚠️ 답변 생성 중 오류가 발생했습니다: {str(e)}"

    debug_print("✅ Tool/LLM 실행 완료")

    return state


# ═══════════════════════════════════════════════════════════════════════════
# 6. 퀴즈 생성 / 채점
# ═══════════════════════════════════════════════════════════════════════════

def _extract_quiz_topic(user_input: str) -> str:
    if "(" in user_input and ")" in user_input:
        start = user_input.rfind("(") + 1
        end = user_input.rfind(")")
        extracted = user_input[start:end].strip()

        if extracted:
            return extracted

    intent_info = classify_intent_info(user_input)
    topic = intent_info.get("topic")

    return topic if topic else "일반주제"


def _extract_quiz_count(user_input: str) -> int:
    text_no_space = user_input.replace(" ", "")

    vague_multi_patterns = [
        "여러개",
        "여러문제",
        "여러문항",
        "몇개",
        "몇문제",
        "몇문항",
    ]

    if any(pattern in text_no_space for pattern in vague_multi_patterns):
        return 3

    kor_num = {
        "한": 1,
        "하나": 1,
        "두": 2,
        "둘": 2,
        "세": 3,
        "셋": 3,
        "네": 4,
        "넷": 4,
        "다섯": 5,
    }

    for kor, num in kor_num.items():
        if re.search(rf"{kor}\s*(개|문제|문항)", user_input):
            return num

    match = re.search(r"([1-5])\s*(개|문제|개의\s*문제|문항)", user_input)

    if match:
        return int(match.group(1))

    return 1


def _handle_quiz_generation(state: OrchestratorState) -> OrchestratorState:
    debug_print("📍 [구조화된 퀴즈 생성] 시작...")

    topic = _extract_quiz_topic(state["user_input"])
    num_questions = _extract_quiz_count(state["user_input"])

    debug_print(f"   🎯 주제: {topic} / 요청 문제 수: {num_questions}개")

    try:
        quiz_display, quiz_metadata_list = create_quiz(
            topic,
            num_questions=num_questions,
        )
        state["search_results"] = quiz_display
        state["quiz_metadata"] = quiz_metadata_list

        if quiz_metadata_list:
            debug_print(
                f"✅ 퀴즈 {len(quiz_metadata_list)}개 생성 완료 "
                f"(정답은 내부 상태에만 저장됨)"
            )

    except Exception as e:
        state["search_results"] = f"❌ 퀴즈 생성에 실패했습니다: {str(e)}"
        state["quiz_metadata"] = None

    return state


def _handle_quiz_grading(state: OrchestratorState) -> OrchestratorState:
    debug_print("📍 [퀴즈 채점] 저장된 정답 메타데이터 기반 채점 시작...")

    user_input = state["user_input"]
    last_quiz = state.get("last_quiz")

    if not _is_answer_submission(user_input):
        state["grading_result"] = {
            "is_gradable": False,
            "message": "방금 입력은 정답 제출이 아니라 질문이나 피드백으로 이해했습니다. 정답으로 저장하지 않을게요.",
        }

        state["search_results"] = state["grading_result"]["message"]
        return state

    if not _has_valid_quiz_answer_metadata(last_quiz):
        state["grading_result"] = {
            "is_gradable": False,
            "message": "채점할 퀴즈 정보가 없습니다. 먼저 퀴즈를 생성해 주세요.",
        }

        state["search_results"] = state["grading_result"]["message"]
        return state

    result = grade_quiz_answer(
        user_answer=user_input,
        quiz_metadata=last_quiz,
    )

    state["grading_result"] = result
    state["search_results"] = result.get("message", "채점 결과를 생성하지 못했습니다.")

    return state


# ═══════════════════════════════════════════════════════════════════════════
# 7. Sub-Agent / 최종 응답
# ═══════════════════════════════════════════════════════════════════════════

def _generate_dynamic_system_prompt(state: OrchestratorState) -> str:
    base_prompt = """
당신은 인공지능학과 학생을 위한 친절한 AI Tutor입니다.
반드시 한국어로 답변하세요.
자료에 근거하여 답변하고, 자료에서 확인되지 않는 내용은 확인되지 않는다고 말하세요.
"""

    if state.get("intent") == Intent.COURSE_SEARCH:
        base_prompt += """
[수업자료 설명 규칙]
- 수업자료, 강의자료, 실습자료를 근거로 설명하세요.
- 개념 → 예시 → 정리 순서로 설명하세요.
- 시험 대비나 요약 요청은 핵심 개념 → 출제 가능 포인트 → 체크리스트 순서로 정리하세요.
"""

    elif state.get("intent") == Intent.POLICY_SEARCH:
        base_prompt += """
[학교 규정 설명 규칙]
- 학교 규정, 교육과정, 졸업요건 관련 질문에 답하세요.
- 단정이 어려운 경우 학과 사무실 확인이 필요하다고 말하세요.
"""

    else:
        base_prompt += """
[일반 설명 규칙]
- 검색 도구 결과를 활용하여 자연스럽게 설명하세요.
- 불필요하게 퀴즈 형식으로 답하지 마세요.
"""

    return base_prompt


def call_sub_agent(state: OrchestratorState) -> OrchestratorState:
    debug_print(f"📍 [Sub-Agent 실행] {state['agent_type'].value} 에이전트 호출 중...")

    if state["agent_type"] == AgentType.LEARNER_MODEL:
        response = run_learner_model_agent(state)

    elif state["agent_type"] == AgentType.TEACHING_STRATEGY:
        response = run_teaching_strategy_agent(state)

    elif state["agent_type"] == AgentType.DIAGNOSTIC:
        response = run_diagnostic_agent(state)

    elif state["agent_type"] == AgentType.FEEDBACK:
        response = run_feedback_agent(state)

    else:
        response = "처리할 수 있는 에이전트를 찾지 못했습니다."

    state["agent_response"] = response

    debug_print("✅ Sub-Agent 실행 완료")

    return state


def run_learner_model_agent(state: OrchestratorState) -> str:
    user_profile = state.get("user_profile") or {}
    weak_topics = user_profile.get("weak_topics", [])
    stats = user_profile.get("stats", {})

    if weak_topics:
        weak_text = "\n".join(
            [
                f"- {topic.get('topic')}: 오답률 {topic.get('weakness_rate', 0):.1f}%"
                for topic in weak_topics[:5]
            ]
        )
    else:
        weak_text = "- 아직 누적된 복습 주제가 없습니다."

    return f"""[학습 상태]

- 퀴즈 풀이 수: {user_profile.get("quiz_count", 0)}
- 평균 정확도: {stats.get("accuracy_rate", 0)}%

[복습이 필요한 주제]
{weak_text}
"""


def run_teaching_strategy_agent(state: OrchestratorState) -> str:
    user_input = state.get("user_input", "")
    weak_topics = state.get("weak_topics_list") or []
    last_learning_topic = state.get("last_learning_topic")
    detected_subject = extract_subject_from_query(user_input)

    # 1. 취약/틀린/오답/복습 추천 요청 → 실제 weak_topics 사용
    if any(word in user_input for word in ["취약", "틀린", "오답", "복습 추천"]):
        if weak_topics:
            return recommend_study_order(weak_topics, mode="weak")
        
        return """[취약 주제 기반 학습 전략]

아직 취약 주제를 판단할 만큼 충분한 오답 기록이 없습니다.
먼저 관심 있는 주제로 퀴즈를 몇 개 풀어보면, 이후에는 오답률을 기준으로 복습 순서를 추천할 수 있습니다.
"""

    # 2. 시험 대비 요청 → mode="exam"
    if any(word in user_input for word in ["시험", "시험 대비", "핵심 개념"]):
        topic = detected_subject or last_learning_topic
        if topic:
            fake_topic = [{"topic": topic, "weakness_rate": None, "weakness_type": "시험 대비"}]
            return recommend_study_order(fake_topic, mode="exam")
        return "시험 대비로 볼 과목이나 주제를 알려주세요."

    # 3. 특정 과목/주제 공부 방법 질문 → mode="topic"
    # 예: "강화학습 공부 어떻게 해야 해?"
    if detected_subject:
        summary = get_concept_summary(detected_subject)
        fake_topic = [{"topic": detected_subject, "weakness_rate": None, "weakness_type": "사용자가 선택한 주제"}]
        order = recommend_study_order(fake_topic, mode="topic")
        return f"{summary}\n\n{order}"

    # 4. 최근 학습 주제 이어서 복습 → mode="recent"
    if last_learning_topic:
        fake_topic = [{"topic": last_learning_topic, "weakness_rate": None, "weakness_type": "최근 학습 주제"}]
        return recommend_study_order(fake_topic, mode="recent")

    # 5. 취약 주제가 있으면 mode="weak"
    if weak_topics:
        return recommend_study_order(weak_topics, mode="weak")

    # 6. 기준이 없을 때 clarification 안내
    return """오늘 공부 방향을 정하려면 기준이 필요합니다.

1. 최근 공부한 주제 이어서 복습하기
2. 퀴즈에서 틀린 주제부터 복습하기
3. 시험 대비용 핵심 개념부터 보기
4. 특정 과목을 직접 선택하기

원하는 번호를 입력해 주세요."""


def run_diagnostic_agent(state: OrchestratorState) -> str:
    weak_topics = state.get("weak_topics_list") or []

    if not weak_topics:
        return """[학습 진단]

아직 진단할 만큼 충분한 퀴즈 풀이 기록이 없습니다.
특정 주제로 퀴즈를 풀어보면 진단이 더 정확해집니다.
"""

    weak_text = "\n".join(
        [
            f"- {topic['topic']}: 오답률 {topic.get('weakness_rate', 0):.1f}%"
            for topic in weak_topics[:5]
        ]
    )

    return f"""[학습 진단]

현재 기록 기준으로 복습이 필요한 주제는 다음과 같습니다.

{weak_text}
"""


def run_feedback_agent(state: OrchestratorState) -> str:
    intent_info = state.get("intent_info") or {}
    last_quiz = state.get("last_quiz")

    feedback_type = intent_info.get("feedback_type")
    requested_topic = intent_info.get("requested_topic")
    actual_topic = intent_info.get("actual_topic")
    reason = intent_info.get("reason", "")
    last_quiz_topic = _get_quiz_topic_from_metadata(last_quiz)

    if feedback_type == "topic_mismatch":
        requested = requested_topic or intent_info.get("topic") or "사용자가 요청한 주제"
        actual = actual_topic or last_quiz_topic or "실제로 생성된 주제"

        return f"""맞습니다. 방금 요청은 "{requested}"에 맞춰 처리되어야 했습니다.

그런데 실제로는 "{actual}" 쪽으로 응답이 생성된 것으로 보입니다.
이 경우는 사용자가 명시한 주제를 우선하지 못한 라우팅 오류입니다.

수정 방향은 다음과 같습니다.

1. 사용자가 명시한 topic이 있으면 그 topic을 최우선으로 사용합니다.
2. 명시 topic이 없을 때만 최근 학습 주제를 사용합니다.
3. 직전 퀴즈를 이어달라는 요청일 때만 직전 퀴즈 주제를 사용합니다.
"""

    if feedback_type == "wrong_intent":
        return """맞습니다. 요청 의도를 잘못 해석하면 안 됩니다.

설명을 요청한 경우에는 설명을 제공하고,
퀴즈를 요청한 경우에만 퀴즈를 생성해야 합니다.
"""

    if feedback_type == "quiz_result_question":
        if last_quiz_topic:
            return f"""말씀하신 내용은 정답 제출이 아니라 퀴즈 결과에 대한 질문으로 이해했습니다.

최근 퀴즈 주제는 "{last_quiz_topic}"입니다.
찍어서 맞혔는지, 실제로 알고 맞혔는지는 현재 대화만으로는 확정할 수 없습니다.

확실히 확인하려면 같은 주제로 다른 문제를 한 번 더 풀어보는 것이 좋습니다."""
        return """말씀하신 내용은 퀴즈 결과에 대한 질문으로 이해했습니다.

다만 현재 확인 가능한 직전 퀴즈 정보가 없어, 정답 판단 과정까지는 설명하기 어렵습니다."""

    if feedback_type == "answer_quality":
        return """답변 품질에 대한 피드백으로 이해했습니다.

검색된 자료가 충분했는지, 질문 의도에 맞게 답변했는지,
수업자료 기반 내용과 일반 개념 보충을 구분했는지 다시 확인해야 합니다."""

    return f"""말씀하신 내용은 피드백으로 이해했습니다.

분류 이유: {reason or '이전 답변이나 흐름에 대한 수정 요청으로 판단했습니다.'}
"""


def generate_final_response(state: OrchestratorState) -> OrchestratorState:
    debug_print("📍 [Orchestrator] 최종 응답 정리 중...")

    if state.get("agent_response"):
        final = state["agent_response"]

    elif state.get("search_results"):
        final = state["search_results"]

    else:
        final = "죄송합니다. 처리 중 알 수 없는 오류가 발생했습니다."

    state["final_response"] = final

    debug_print("✅ 최종 응답 정리 완료")

    return state


# ═══════════════════════════════════════════════════════════════════════════
# 8. Graph / 클래스 / CLI
# ═══════════════════════════════════════════════════════════════════════════

def create_orchestrator_graph():
    graph = StateGraph(OrchestratorState)

    graph.add_node("route_intent", route_intent)
    graph.add_node("select_tools", select_tools)
    graph.add_node("call_tools", call_tools_directly)
    graph.add_node("call_sub_agent", call_sub_agent)
    graph.add_node("generate_response", generate_final_response)

    graph.add_edge("route_intent", "select_tools")

    graph.add_conditional_edges(
        "select_tools",
        route_to_agent_or_tools,
        {
            "call_tools": "call_tools",
            "call_sub_agent": "call_sub_agent",
        },
    )

    graph.add_edge("call_tools", "generate_response")
    graph.add_edge("call_sub_agent", "generate_response")
    graph.add_edge("generate_response", END)

    graph.set_entry_point("route_intent")

    return graph.compile()


class AIOrchestrator:
    def __init__(self, student_id: str, use_json: bool = False):
        self.graph = create_orchestrator_graph()
        self.chat_history = []
        self.student_id = student_id
        self.current_quiz: Optional[Any] = None
        self.last_quiz_topic: Optional[str] = None
        self.last_grading_result: Optional[Dict[str, Any]] = None
        self.last_learning_topic: Optional[str] = None
        self.pending_clarification: Optional[Dict[str, Any]] = None

        self.user_manager = UserManager(
            db_path=USER_DB_PATH,
            use_json=use_json,
        )

        self._load_user_data()

    def _load_user_data(self):
        user_data = self.user_manager.load_user(self.student_id)

        for msg in user_data["chat_history"]:
            if msg["role"] == "user":
                self.chat_history.append(HumanMessage(content=msg["content"]))

            elif msg["role"] == "assistant":
                self.chat_history.append(AIMessage(content=msg["content"]))

        self.user_profile = {
            "student_id": self.student_id,
            "chat_history_count": len(user_data["chat_history"]),
            "quiz_count": len(user_data["quiz_results"]),
            "weak_topics": user_data["weak_topics"],
            "stats": user_data["stats"],
        }

        self._restore_last_learning_topic_from_history(user_data["chat_history"])

    def _restore_last_learning_topic_from_history(self, chat_history: List[dict]):
        recent_messages = list(reversed(chat_history[-20:]))

        for msg in recent_messages:
            if msg.get("role") != "user":
                continue

            content = msg.get("content", "").strip()

            if not content:
                continue

            intent_info = classify_intent_info(content)
            intent = _intent_from_info(intent_info)

            if intent in [Intent.SEARCH, Intent.COURSE_SEARCH]:
                topic = intent_info.get("topic")
                subject = extract_subject_from_query(content)

                if topic:
                    self.last_learning_topic = topic
                    debug_print(f"🧠 [이전 학습 주제 복원] {self.last_learning_topic}")
                    return

                if subject:
                    self.last_learning_topic = subject
                    debug_print(f"🧠 [이전 학습 주제 복원] {self.last_learning_topic}")
                    return

    def _resolve_pending_clarification(self, user_input: str) -> Optional[str]:
        """
        직전에 선택지를 제시한 상태에서 사용자가 번호나 텍스트를 입력하면,
        선택지를 실제 실행 가능한 입력으로 변환합니다.

        지원하는 다중 선택:
        - "1 2 3 4" (공백 구분)
        - "1,2,3,4" (쉼표 구분)
        - "1번 2번 3번" (한국어)
        - "다 해줘", "전부", "전체", "모두" (전체 선택)
        """
        if not self.pending_clarification:
            return None

        mode = self.pending_clarification.get("mode")

        if mode == "awaiting_subject":
            subject = user_input.strip()
            self.pending_clarification = None

            if not subject:
                return "공부할 과목명을 입력해 주세요."

            return f"{subject} 과목을 기준으로 오늘 공부 순서를 추천해줘"

        options = self.pending_clarification.get("clarification_options") or []
        original_input = self.pending_clarification.get("original_user_input", "")

        user_text = user_input.strip()
        selected_indices = []
        selected_texts = []

        # 다중 선택 감지: "1 2 3 4", "1,2,3,4", "1번 2번", "다 해줘" 등
        select_all_keywords = ["다 해줘", "전부", "전체", "모두", "다", "올", "all"]
        
        if any(keyword in user_text for keyword in select_all_keywords):
            # 모든 옵션 선택
            selected_indices = list(range(1, len(options) + 1))
            selected_texts = options[:]
        else:
            # 번호 추출
            import re
            numbers = re.findall(r'\d+', user_text)
            
            if numbers:
                # 여러 번호가 입력된 경우
                for num_str in numbers:
                    idx = int(num_str)
                    if 1 <= idx <= len(options):
                        if idx not in selected_indices:
                            selected_indices.append(idx)
                            selected_texts.append(options[idx - 1])
                
                # 번호가 여러 개 또는 단일 번호 모두 처리
                if not selected_indices:
                    option_text = "\n".join(
                        [f"{idx + 1}. {option}" for idx, option in enumerate(options)]
                    )
                    return f"""선택지를 번호로 입력해 주세요.

{option_text}"""
            else:
                # 텍스트 기반 선택 (단일 선택만 지원)
                for idx, option in enumerate(options, start=1):
                    if user_text in option or option in user_text:
                        selected_indices.append(idx)
                        selected_texts.append(option)
                        break

        if not selected_texts:
            # 사용자가 clarification 선택지가 아니라 새 질문을 입력한 경우
            if not user_text.isdigit() and not any(keyword in user_text for keyword in select_all_keywords):
                self.pending_clarification = None
                return None

            option_text = "\n".join(
                [f"{idx + 1}. {option}" for idx, option in enumerate(options)]
            )
            return f"""선택지를 번호로 입력해 주세요.

{option_text}"""

        self.pending_clarification = None

        # 학습 추천 특화 처리
        study_options = [
            "최근 공부한 주제 이어서 복습하기",
            "퀴즈에서 틀린 주제부터 복습하기",
            "시험 대비용 핵심 개념부터 보기",
            "특정 과목을 직접 선택하기",
        ]

        is_study_recommendation_clarification = (
            len(options) == 4
            and all(opt in options for opt in study_options)
        )

        if is_study_recommendation_clarification and len(selected_indices) == 1:
            # 학습 추천 특화 처리: 단일 선택만 특화 로직 적용
            selected_index = selected_indices[0]
            last_topic = self.last_learning_topic

            if selected_index == 1:
                if last_topic:
                    return f"{last_topic} 주제를 이어서 복습할 수 있도록 오늘 공부 순서를 추천해줘"
                return "최근 공부한 주제를 이어서 복습할 수 있도록 오늘 공부 순서를 추천해줘"

            if selected_index == 2:
                return "퀴즈에서 틀린 취약 주제를 기준으로 오늘 공부 순서를 추천해줘"

            if selected_index == 3:
                if last_topic:
                    return f"{last_topic} 주제를 시험 대비용 핵심 개념 중심으로 공부할 순서를 추천해줘"
                return "시험 대비용 핵심 개념 중심으로 오늘 공부 순서를 추천해줘"

            if selected_index == 4:
                self.pending_clarification = {
                    "original_user_input": "특정 과목을 기준으로 공부 순서 추천",
                    "clarification_question": "공부할 과목명을 입력해 주세요.",
                    "clarification_options": [],
                    "mode": "awaiting_subject",
                }

                return """공부할 과목명을 입력해 주세요.

예:
- 기계학습
- 딥러닝
- 강화학습
- 자연어처리
- 인공지능 시스템"""

        # 다중 선택 또는 일반 clarification: LLM에게 위임
        if len(selected_texts) > 1:
            selected_text = "\n".join([f"- {text}" for text in selected_texts])
            return f"""{original_input}

사용자는 아래 항목을 모두 포함한 답변을 원합니다:
{selected_text}"""
        
        # 단일 선택인 경우
        selected_text = selected_texts[0] if selected_texts else ""
        
        if "구현" in selected_text or "조언" in selected_text:
            return f"{original_input}\n\n사용자는 '{selected_text}' 방향의 답변을 원합니다. 실제 구현 절차와 필요한 구성요소 중심으로 설명해줘."

        if "개념" in selected_text or "알고리즘" in selected_text:
            return f"{original_input}\n\n사용자는 '{selected_text}' 방향의 답변을 원합니다. 관련 개념과 알고리즘 중심으로 설명해줘."

        return f"{original_input}\n\n사용자 선택: {selected_text}"

    def process(self, user_input: str) -> str:
        # 1순위: 현재 채점 가능한 퀴즈가 있고 입력이 답안 형식이면 clarification보다 먼저 채점
        if self.current_quiz and _is_answer_submission(user_input):
            pass

        elif self.pending_clarification:
            resolved_input = self._resolve_pending_clarification(user_input)

            if resolved_input and (
                resolved_input.startswith("선택지를 번호로 입력해 주세요.")
                or resolved_input.startswith("공부할 과목명을 입력해 주세요.")
            ):
                return resolved_input

            if resolved_input:
                user_input = resolved_input

            # resolved_input이 None이면 pending clarification이 해제된 새 질문이므로 원래 user_input 그대로 진행

        debug_print(f"\n{'=' * 70}")
        debug_print(f"🎯 Orchestrator 처리 시작 | 입력: {user_input}")
        debug_print(f"{'-' * 70}")

        self.chat_history.append(HumanMessage(content=user_input))
        self.user_manager.save_chat_message(
            self.student_id,
            "user",
            user_input,
        )

        initial_state: OrchestratorState = {
            "user_input": user_input,
            "intent": None,
            "intent_info": None,
            "agent_type": None,
            "tools_to_use": [],
            "messages": self.chat_history,
            "search_results": None,
            "user_profile": self.user_profile,
            "agent_response": None,
            "final_response": None,
            "error_message": None,
            "clarification_response": None,
            "user_manager": self.user_manager,
            "student_id": self.student_id,
            "weak_topics_list": [],
            "quiz_metadata": None,
            "last_quiz": self.current_quiz,
            "last_quiz_topic": self.last_quiz_topic,
            "grading_result": None,
            "last_learning_topic": self.last_learning_topic,
        }

        try:
            final_state = self.graph.invoke(initial_state)

            debug_print(f"{'-' * 70}")
            debug_print("✅ Orchestrator 처리 완료")
            debug_print(f"{'=' * 70}\n")

            final_response = final_state["final_response"]
            intent_info = final_state.get("intent_info") or {}

            if intent_info.get("needs_clarification"):
                self.pending_clarification = {
                    "original_user_input": user_input,
                    "clarification_question": intent_info.get("clarification_question"),
                    "clarification_options": intent_info.get("clarification_options") or [],
                }

            if final_state.get("quiz_metadata"):
                self.current_quiz = final_state["quiz_metadata"]
                self.last_quiz_topic = _get_quiz_topic_from_metadata(self.current_quiz)

            if final_state.get("grading_result"):
                self.last_grading_result = final_state["grading_result"]

            if (
                final_state.get("intent") == Intent.QUIZ_GRADING
                and final_state.get("grading_result")
                and final_state["grading_result"].get("is_gradable")
            ):
                self.current_quiz = None

            self._update_last_learning_topic(user_input, final_state)

            self.chat_history.append(AIMessage(content=final_response))
            self.user_manager.save_chat_message(
                self.student_id,
                "assistant",
                final_response,
            )

            self._auto_save_quiz_result(final_state)
            self._refresh_user_profile()

            return final_response

        except Exception as e:
            return f"❌ Orchestrator 에러: {str(e)}"

    def _update_last_learning_topic(self, user_input: str, final_state: dict):
        intent_info = final_state.get("intent_info") or {}

        # clarification만 한 경우에는 최근 학습 주제로 저장하지 않음
        if intent_info.get("needs_clarification"):
            debug_print("🧠 [최근 학습 주제 저장 안 함] clarification 응답")
            return

        if final_state.get("intent") not in [Intent.SEARCH, Intent.COURSE_SEARCH]:
            return

        if intent_info.get("use_previous_topic"):
            debug_print(f"🧠 [최근 학습 주제 유지] {self.last_learning_topic}")
            return

        topic = intent_info.get("topic")
        subject = _get_subject_from_state(final_state)

        if topic:
            self.last_learning_topic = topic

        elif subject:
            self.last_learning_topic = subject

        if self.last_learning_topic:
            debug_print(f"🧠 [최근 학습 주제 저장] {self.last_learning_topic}")

    def _refresh_user_profile(self):
        user_data = self.user_manager.load_user(self.student_id)

        self.user_profile = {
            "student_id": self.student_id,
            "chat_history_count": len(user_data["chat_history"]),
            "quiz_count": len(user_data["quiz_results"]),
            "weak_topics": user_data["weak_topics"],
            "stats": user_data["stats"],
        }

    def _auto_save_quiz_result(self, final_state: dict):
        if final_state.get("intent") != Intent.QUIZ_GRADING:
            return

        grading_result = final_state.get("grading_result")

        if not grading_result or not grading_result.get("is_gradable"):
            return

        question_results = grading_result.get("question_results")

        if question_results:
            for item in question_results:
                topic = item.get("topic", grading_result.get("topic", "일반주제"))
                is_correct = item.get("is_correct", False)
                question_index = item.get("question_index", 1)

                self.user_manager.save_quiz_result(
                    student_id=self.student_id,
                    topic=topic,
                    score=100 if is_correct else 0,
                    total_score=100,
                    is_correct=is_correct,
                )

                debug_print(
                    f"💾 문제별 퀴즈 결과 저장: {topic} 문제 {question_index} - "
                    f"{'정답 ✅' if is_correct else '오답 ❌'}"
                )

            debug_print(
                f"💾 전체 퀴즈 점수 계산 완료: "
                f"{grading_result.get('topic', '일반주제')} - "
                f"{grading_result.get('correct_count', 0)}/"
                f"{grading_result.get('total_questions', 0)}개 정답, "
                f"{grading_result.get('score_percent', 0)}%"
            )

            return

        topic = grading_result.get("topic", "일반주제")
        is_correct = grading_result.get("is_correct", False)

        self.user_manager.save_quiz_result(
            student_id=self.student_id,
            topic=topic,
            score=100 if is_correct else 0,
            total_score=100,
            is_correct=is_correct,
        )

        debug_print(
            f"💾 퀴즈 결과 자동 저장: {topic} - "
            f"{'정답 ✅' if is_correct else '오답 ❌'}"
        )

    def get_user_stats(self) -> Dict[str, Any]:
        user_data = self.user_manager.load_user(self.student_id)
        conversation_turns = len(user_data["chat_history"]) // 2

        return {
            "student_id": self.student_id,
            "total_conversations": conversation_turns,
            "quiz_results": len(user_data["quiz_results"]),
            "accuracy_rate": user_data["stats"]["accuracy_rate"],
            "weak_topics": user_data["weak_topics"],
            "stats": user_data["stats"],
        }


if __name__ == "__main__":
    student_id = input("👤 학번을 입력하세요: ").strip()

    if not student_id:
        student_id = "S001"

    orchestrator = AIOrchestrator(student_id, use_json=False)

    print("\n무엇을 도와드릴까요?")

    while True:
        user_input = input("\n👤 질문: ").strip()

        if user_input.lower() in ["exit", "quit", "종료"]:
            print("\n학습 기록이 저장되었습니다.")
            break

        if user_input.lower() in ["내 통계", "학습 통계", "나의 학습 통계", "내 학습 통계", "내 학습 기록", "나의 학습 기록", "내 퀴즈 기록", "내 취약 주제", "나의 취약 주제"]:
            stats = orchestrator.get_user_stats()

            print("\n📊 현재 학습 통계:")
            print(f"   - 퀴즈 풀이: {stats['quiz_results']}개")
            print(f"   - 평균 정확도: {stats['accuracy_rate']}%")

            if stats["weak_topics"]:
                print("   - 복습이 필요한 주제:")

                for topic in stats["weak_topics"]:
                    print(f"     • {topic['topic']}: 오답률 {topic['weakness_rate']:.1f}%")

            else:
                print("   - 아직 누적된 복습 주제가 없습니다.")

            continue

        if not user_input:
            continue

        response = orchestrator.process(user_input)

        print(f"\n📚 AI Tutor:\n{response}\n")