"""
Quiz Tools - 수업자료 기반 객관식 퀴즈 생성 및 채점
"""

import json
import re
from typing import Dict, Any, Optional, Tuple, List

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from tools.search_tools import search_course_material

from config import (
    DEV_MODE,
    debug_print,
    QUIZ_LLM_MODEL,
    QUIZ_LLM_TEMPERATURE,
)

llm = ChatOllama(
    model=QUIZ_LLM_MODEL,
    temperature=QUIZ_LLM_TEMPERATURE,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1. JSON 파싱 Helper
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


def _normalize_answer(answer: Any) -> Optional[int]:
    try:
        answer_int = int(str(answer).replace("번", "").strip())

        if answer_int in [1, 2, 3, 4]:
            return answer_int

    except Exception:
        return None

    return None


def _extract_user_answer(user_answer: str) -> Optional[int]:
    """
    단일 정답 입력을 추출합니다.
    예: 2, 2번, 정답은 2, 정답은 2번
    """
    text = user_answer.strip()
    match = re.match(r"^(정답은\s*)?([1-4])(번)?$", text)

    if not match:
        return None

    return int(match.group(2))


def _extract_user_answers(user_answer: str) -> List[int]:
    """
    단일/다중 정답 입력을 모두 추출합니다.

    예:
    - "2" -> [2]
    - "2번" -> [2]
    - "1 3 2" -> [1, 3, 2]
    - "1번 3번 2번" -> [1, 3, 2]
    - "1,3,2" -> [1, 3, 2]
    - "132" -> [1, 3, 2]
    - "233" -> [2, 3, 3]
    - "정답 2번, 3번, 3번" -> [2, 3, 3]
    """
    text = user_answer.strip()

    if "정답" in text:
        text = text.split("정답", 1)[1].strip()

    text = text.replace("은", "").replace("는", "")
    text = text.replace("번", " ")
    text = re.sub(r"[,/|]+", " ", text).strip()

    tokens = text.split()

    if len(tokens) > 1:
        answers = []

        for token in tokens:
            if token in ["1", "2", "3", "4"]:
                answers.append(int(token))

        return answers

    compact = re.sub(r"\s+", "", text)

    if len(compact) > 1 and compact.isdigit():
        return [int(ch) for ch in compact if ch in ["1", "2", "3", "4"]]

    match = re.match(r"^[1-4]$", compact)

    if match:
        return [int(compact)]

    return []


# ═══════════════════════════════════════════════════════════════════════════
# 2. 단일 퀴즈 생성
# ═══════════════════════════════════════════════════════════════════════════

def _create_single_quiz(
    topic: str,
    context: str,
    exclude_questions: Optional[List[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    단일 퀴즈 1개를 생성합니다.
    """
    exclude_hint = ""

    if exclude_questions:
        exclude_text = "\n".join([f"- {q}" for q in exclude_questions])
        exclude_hint = f"""
[이미 생성된 문제 — 중복 금지]
{exclude_text}
위 문제와 유사하거나 같은 내용의 문제를 만들지 마세요.
"""

    system_prompt = f"""
당신은 인공지능학과 수업자료 기반 퀴즈 출제 도구입니다.
반드시 한국어로 객관식 문제 1개만 만드세요.
반드시 JSON만 출력하세요. 다른 텍스트는 절대 출력하지 마세요.

[핵심 규칙]
- 문제는 반드시 topic을 직접적으로 다뤄야 합니다.
- topic이 "VAE"면 VAE 문제만, "GAN"이면 GAN 문제만 내세요.
- topic 범위를 벗어난 개념을 정답으로 만들지 마세요.
- 정답은 1~4 중 하나여야 합니다.
- 보기 4개는 서로 겹치지 않아야 합니다.
- question과 options에 정답 번호나 "정답"이라는 표현을 절대 넣지 마세요.

[다양성 규칙]
- 이미 생성된 문제와 같은 개념을 다시 묻지 마세요.
- 문장만 바꾸고 같은 정답을 반복하는 문제를 만들지 마세요.
- 여러 문제를 생성하는 경우 각 문제는 서로 다른 하위 개념을 다뤄야 합니다.
- 강화학습 주제라면 Agent, Environment, State, Action, Reward, Policy, Value Function, Q-learning, Exploration/Exploitation 중 가능한 서로 다른 개념을 선택하세요.
- 생성 모델 주제라면 VAE, GAN, Diffusion, Latent Space, Generator, Discriminator, Noise, Sampling 중 가능한 서로 다른 개념을 선택하세요.
- 이전 문제에서 Agent를 물었다면 다음 문제는 Reward, State, Action, Policy 등 다른 개념을 물어야 합니다.
{exclude_hint}

[JSON 형식]
{{
  "topic": "퀴즈 주제",
  "concept": "문제가 다루는 하위 개념",
  "question": "문제 문장",
  "options": ["보기1", "보기2", "보기3", "보기4"],
  "answer": 1,
  "explanation": "정답 해설",
  "sources": ["자료명"]
}}
"""

    user_prompt = f"""
[요청 topic]
{topic}

[검색된 수업자료]
{context}

위 자료를 바탕으로 topic과 직접 관련된 객관식 문제 1개를 JSON으로 생성하세요.
"""

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        quiz_data = _safe_extract_json(response.content)

        if not quiz_data:
            return None, "LLM 응답에서 JSON을 파싱하지 못했습니다."

        question = str(quiz_data.get("question", "")).strip()
        options = quiz_data.get("options", [])
        answer = _normalize_answer(quiz_data.get("answer"))
        explanation = str(quiz_data.get("explanation", "")).strip()
        sources = quiz_data.get("sources", [])

        if not question:
            return None, "문제 문장이 비어 있습니다."

        if not isinstance(options, list) or len(options) != 4:
            return None, "보기는 반드시 4개여야 합니다."

        if answer is None:
            return None, "정답 번호는 1~4 중 하나여야 합니다."

        if not explanation:
            explanation = "자료 기반 해설이 충분히 생성되지 않았습니다."

        if not isinstance(sources, list):
            sources = [str(sources)]

        return {
            "topic": str(quiz_data.get("topic") or topic).strip(),
            "concept": str(quiz_data.get("concept") or "").strip(),
            "question": question,
            "options": options,
            "answer": answer,
            "explanation": explanation,
            "sources": sources,
        }, None

    except Exception as e:
        return None, str(e)


# ═══════════════════════════════════════════════════════════════════════════
# 3. 퀴즈 세트 생성
# ═══════════════════════════════════════════════════════════════════════════

def create_quiz(
    topic: str,
    num_questions: int = 1,
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    """
    주제 기반 객관식 퀴즈를 num_questions개 생성합니다.
    """
    topic = topic.strip() if topic else "일반주제"
    num_questions = max(1, min(num_questions, 5))

    debug_print(f"📚 [퀴즈 생성] 주제: {topic} / 문제 수: {num_questions}개")

    try:
        context = search_course_material.invoke({"query": topic})
    except Exception:
        context = "자료 검색 중 오류가 발생했습니다."

    quiz_list = []
    generated_questions = []
    failed_count = 0

    for i in range(num_questions):
        debug_print(f"   📝 문제 {i + 1}/{num_questions} 생성 중...")

        quiz_data, error = _create_single_quiz(
            topic=topic,
            context=context,
            exclude_questions=generated_questions,
        )

        if quiz_data:
            quiz_list.append(quiz_data)
            concept = quiz_data.get("concept", "")
            generated_questions.append(
                f"{quiz_data['question']} / concept: {concept}"
            )
        else:
            failed_count += 1
            debug_print(f"   ⚠️ 문제 {i + 1} 생성 실패: {error}")

    if not quiz_list:
        fallback = (
            f"'{topic}' 주제에 대한 퀴즈를 생성하는 중 오류가 발생했습니다.\n"
            f"다시 시도하거나 다른 주제로 요청해 주세요."
        )
        return fallback, None

    display_parts = []

    for idx, q in enumerate(quiz_list, start=1):
        options = q["options"]
        part = (
            f"### 문제 {idx}\n"
            f"{q['question']}\n\n"
            f"1. {options[0]}\n"
            f"2. {options[1]}\n"
            f"3. {options[2]}\n"
            f"4. {options[3]}"
        )
        display_parts.append(part)

    quiz_display = "\n\n".join(display_parts)

    if len(quiz_list) == 1:
        quiz_display += "\n\n정답을 숫자로 입력해 주세요. 예: 2"
    else:
        quiz_display += "\n\n정답을 각 문제 순서대로 입력해 주세요. 예: 1 3 2"

    if failed_count > 0:
        quiz_display += f"\n\n참고: {failed_count}개 문제는 생성에 실패했습니다."

    debug_print(f"✅ [퀴즈 생성 완료] {len(quiz_list)}개 생성 (정답은 내부 상태에만 저장)")

    return quiz_display, quiz_list


# ═══════════════════════════════════════════════════════════════════════════
# 4. LangChain Tool
# ═══════════════════════════════════════════════════════════════════════════

@tool
def generate_quiz(topic: str) -> str:
    """
    주어진 topic에 대해 객관식 퀴즈를 생성합니다.
    사용자 표시용 문제만 반환합니다.
    """
    quiz_display, _ = create_quiz(topic, num_questions=1)
    return quiz_display


# ═══════════════════════════════════════════════════════════════════════════
# 5. 퀴즈 채점
# ═══════════════════════════════════════════════════════════════════════════

def grade_quiz_answer(
    user_answer: str,
    quiz_metadata: Optional[Any],
) -> Dict[str, Any]:
    """
    저장된 quiz_metadata를 기준으로 채점합니다.

    지원 형식:
    - 단일 퀴즈: "2", "2번"
    - 다중 퀴즈: "1 3 2", "1번 3번 2번", "1,3,2"
    """
    if isinstance(quiz_metadata, dict):
        quiz_list = [quiz_metadata]

    elif isinstance(quiz_metadata, list) and quiz_metadata:
        quiz_list = quiz_metadata

    else:
        return {
            "is_gradable": False,
            "is_correct": False,
            "topic": "일반주제",
            "message": "채점할 퀴즈 정보가 없습니다. 먼저 퀴즈를 생성해 주세요.",
        }

    answers = _extract_user_answers(user_answer)

    if not answers:
        return {
            "is_gradable": False,
            "is_correct": False,
            "topic": quiz_list[0].get("topic", "일반주제"),
            "message": "정답은 1~4 중 하나의 숫자로 입력해 주세요. 여러 문제는 예: 1 3 2 형식으로 입력해 주세요.",
        }

    if len(quiz_list) > 1 and len(answers) != len(quiz_list):
        return {
            "is_gradable": False,
            "is_correct": False,
            "topic": quiz_list[0].get("topic", "일반주제"),
            "message": (
                f"현재 퀴즈는 총 {len(quiz_list)}문제입니다.\n"
                f"정답도 {len(quiz_list)}개를 순서대로 입력해 주세요.\n\n"
                f"예: 1 3 2"
            ),
        }

    if len(quiz_list) == 1 and len(answers) > 1:
        return {
            "is_gradable": False,
            "is_correct": False,
            "topic": quiz_list[0].get("topic", "일반주제"),
            "message": "현재 퀴즈는 1문제입니다. 정답 하나만 입력해 주세요. 예: 2",
        }

    question_results: List[Dict[str, Any]] = []
    correct_count = 0
    message_parts = []

    for idx, quiz in enumerate(quiz_list, start=1):
        selected = answers[idx - 1]
        correct_answer = _normalize_answer(quiz.get("answer"))
        topic = quiz.get("topic", "일반주제")
        question = quiz.get("question", "")
        options: List[str] = quiz.get("options", [])
        explanation = quiz.get("explanation", "")
        sources = quiz.get("sources", [])

        if correct_answer is None:
            is_correct = False
            result_line = "⚠️ 저장된 정답 정보가 올바르지 않아 이 문제는 채점할 수 없습니다."

        else:
            is_correct = selected == correct_answer

            if is_correct:
                correct_count += 1
                result_line = f"✅ [문제 {idx}] 정답입니다! 선택: {selected}번 / 정답: {correct_answer}번"

            else:
                result_line = f"❌ [문제 {idx}] 틀렸습니다. 선택: {selected}번 / 정답: {correct_answer}번"

        option_text = ""

        if isinstance(options, list) and len(options) == 4:
            option_text = (
                f"1. {options[0]}\n"
                f"2. {options[1]}\n"
                f"3. {options[2]}\n"
                f"4. {options[3]}"
            )

        source_text = "\n".join([f"- {s}" for s in sources]) if sources else "자료 출처 정보가 없습니다."

        message_parts.append(
            f"{result_line}\n\n"
            f"**문제**\n\n{question}\n\n"
            f"**보기**\n\n{option_text}\n\n"
            f"**해설**\n\n{explanation}\n\n"
            f"**근거 자료**\n\n{source_text}"
        )

        question_results.append({
            "question_index": idx,
            "topic": topic,
            "question": question,
            "selected_answer": selected,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "explanation": explanation,
            "sources": sources,
        })

    total_questions = len(quiz_list)
    score_percent = round((correct_count / total_questions) * 100, 2)
    all_correct = correct_count == total_questions
    main_topic = quiz_list[0].get("topic", "일반주제")

    summary = f"""### 전체 채점 결과
- 총 문제 수: {total_questions}문제
- 맞힌 개수: {correct_count}개
- 틀린 개수: {total_questions - correct_count}개
- 전체 점수: {score_percent}%
"""

    full_message = summary + "\n" + "\n\n".join(message_parts)

    return {
        "is_gradable": True,
        "is_correct": all_correct,
        "topic": main_topic,
        "score": score_percent,
        "score_percent": score_percent,
        "correct_count": correct_count,
        "total_questions": total_questions,
        "question_results": question_results,
        "message": full_message,
    }