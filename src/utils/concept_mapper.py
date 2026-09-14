"""
Concept Mapper - 개념 관계망 조회 유틸리티

역할:
1. concept_map.json을 로드하여 개념 간 관계 조회
2. 취약 주제 기반 선행 개념 추천
3. 학습 순서 자동 생성
4. ai_orchestrator.py의 run_teaching_strategy_agent에서 호출
"""

import os
import json
from typing import Optional, List, Dict, Any


# ──────────────────────────────────────────────
# 1. 개념 맵 로드
# ──────────────────────────────────────────────

_CONCEPT_MAP_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "concept_map.json",
)

_concept_map: Optional[Dict[str, Any]] = None


def _load_concept_map() -> Dict[str, Any]:
    global _concept_map

    if _concept_map is not None:
        return _concept_map

    try:
        with open(_CONCEPT_MAP_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            _concept_map = data.get("concepts", {})
    except FileNotFoundError:
        _concept_map = {}

    return _concept_map


# ──────────────────────────────────────────────
# 2. 단일 개념 조회
# ──────────────────────────────────────────────

def get_concept(topic: str) -> Optional[Dict[str, Any]]:
    """
    개념명으로 개념 정보를 조회합니다.
    공백 차이나 대소문자 차이도 허용합니다.
    """
    concepts = _load_concept_map()

    # 정확히 일치
    if topic in concepts:
        return concepts[topic]

    # 공백 제거 후 비교
    topic_compact = topic.replace(" ", "").lower()

    for key, value in concepts.items():
        if key.replace(" ", "").lower() == topic_compact:
            return value

    # 부분 일치 (포함 관계)
    for key, value in concepts.items():
        if topic_compact in key.replace(" ", "").lower():
            return value
        if key.replace(" ", "").lower() in topic_compact:
            return value

    return None


def get_concept_name(topic: str) -> Optional[str]:
    """
    개념 정보의 실제 키(이름)를 반환합니다.
    """
    concepts = _load_concept_map()

    if topic in concepts:
        return topic

    topic_compact = topic.replace(" ", "").lower()

    for key in concepts:
        if key.replace(" ", "").lower() == topic_compact:
            return key

    for key in concepts:
        if topic_compact in key.replace(" ", "").lower():
            return key
        if key.replace(" ", "").lower() in topic_compact:
            return key

    return None


# ──────────────────────────────────────────────
# 3. 선행 개념 조회
# ──────────────────────────────────────────────

def get_prerequisites(topic: str, depth: int = 1) -> List[str]:
    """
    특정 개념의 선행 개념 목록을 반환합니다.

    Args:
        topic: 개념명
        depth: 조회 깊이 (1=직접 선행, 2=선행의 선행 포함)

    Returns:
        선행 개념 목록 (중복 없음, 학습 순서대로)
    """
    concept = get_concept(topic)

    if not concept:
        return []

    direct_prerequisites = concept.get("prerequisites", [])

    if depth <= 1 or not direct_prerequisites:
        return direct_prerequisites

    # 2단계 이상: 선행의 선행도 포함
    all_prerequisites = []
    visited = set()

    def _collect(t: str, current_depth: int):
        c = get_concept(t)
        if not c:
            return
        for pre in c.get("prerequisites", []):
            if pre not in visited and current_depth < depth:
                visited.add(pre)
                _collect(pre, current_depth + 1)
                all_prerequisites.append(pre)

    for pre in direct_prerequisites:
        if pre not in visited:
            visited.add(pre)
            _collect(pre, 1)
            all_prerequisites.append(pre)

    return all_prerequisites


# ──────────────────────────────────────────────
# 4. 취약 주제 기반 학습 순서 추천
# ──────────────────────────────────────────────

def recommend_study_order(weak_topics: List[Dict[str, Any]], mode: str = "weak") -> str:
    """
    취약 주제 목록을 받아 최적의 학습 순서를 추천합니다.

    Args:
        weak_topics: UserManager.get_weak_topics() 반환값
        mode: 추천 모드
            - "weak": 실제 취약 주제 기반 추천
            - "recent": 최근 학습 주제 기반 복습 추천
            - "exam": 시험 대비 핵심 개념 추천
            - "topic": 특정 주제 공부 방법 추천

    Returns:
        학습 순서 추천 문자열
    """
    if not weak_topics:
        return "아직 취약 주제가 없습니다. 퀴즈를 풀어보면 복습 추천이 더 정확해집니다."

    # 제목 결정
    title_map = {
        "weak": "[취약 주제 기반 학습 순서 추천]",
        "recent": "[최근 학습 주제 기반 복습 순서 추천]",
        "exam": "[시험 대비 핵심 개념 학습 순서 추천]",
        "topic": "[주제 기반 학습 순서 추천]",
    }
    title = title_map.get(mode, "[학습 순서 추천]")

    lines = [f"{title}\n"]
    added_concepts = set()

    for item in weak_topics[:3]:
        topic = item.get("topic", "")
        weakness_rate = item.get("weakness_rate", 0)
        weakness_type = item.get("weakness_type", "")

        concept_name = get_concept_name(topic)
        concept = get_concept(topic)

        lines.append(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        
        # mode에 따라 레이블 결정
        if mode == "weak":
            lines.append(f"📌 취약 주제: {topic}")
            lines.append(f"   오답률: {weakness_rate:.1f}% / 유형: {weakness_type}")
        else:
            lines.append(f"📌 학습 주제: {topic}")
            lines.append(f"   추천 기준: {weakness_type}")

        if concept:
            prerequisites = get_prerequisites(topic, depth=2)
            unlearned_prerequisites = [
                p for p in prerequisites
                if p not in added_concepts
            ]

            if unlearned_prerequisites:
                lines.append(f"\n   📚 먼저 복습해야 할 선행 개념:")
                for pre in unlearned_prerequisites[-3:]:
                    pre_concept = get_concept(pre)
                    diff = pre_concept.get("difficulty", 1) if pre_concept else 1
                    diff_label = {1: "입문", 2: "기초", 3: "중급", 4: "심화"}.get(diff, "중급")
                    lines.append(f"     • {pre} ({diff_label})")
                    added_concepts.add(pre)

            lines.append(f"\n   🎯 학습 포인트 ({topic}):")
            quiz_topics = concept.get("quiz_topics", [])
            if quiz_topics:
                for qt in quiz_topics[:4]:
                    lines.append(f"     • {qt}")

            next_concepts = concept.get("next_concepts", [])
            if next_concepts:
                lines.append(f"\n   ➡️  다음 학습 추천: {', '.join(next_concepts[:3])}")

        else:
            lines.append("   (개념 맵에 등록되지 않은 주제입니다. RAG 검색으로 확인하세요.)")

        lines.append("")
        added_concepts.add(topic)

    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("\n[추천 공부 순서]")
    study_order = []

    for item in weak_topics[:3]:
        topic = item.get("topic", "")
        prerequisites = get_prerequisites(topic, depth=2)
        for pre in prerequisites:
            if pre not in study_order:
                study_order.append(pre)
        if topic not in study_order:
            study_order.append(topic)

    for idx, concept_name in enumerate(study_order[:6], start=1):
        c = get_concept(concept_name)
        diff = c.get("difficulty", 1) if c else 1
        marker = "🔴" if diff >= 4 else "🟡" if diff >= 3 else "🟢"
        lines.append(f"  {idx}. {marker} {concept_name}")

    return "\n".join(lines)


def get_related_quiz_topics(topic: str) -> List[str]:
    """
    특정 개념의 퀴즈 출제 가능 세부 주제 목록을 반환합니다.
    """
    concept = get_concept(topic)

    if not concept:
        return [topic]

    return concept.get("quiz_topics", [topic])


def get_concept_summary(topic: str) -> str:
    """
    특정 개념의 요약 정보를 문자열로 반환합니다.
    """
    concept = get_concept(topic)

    if not concept:
        return f"'{topic}'은 개념 맵에 등록되지 않은 주제입니다."

    prerequisites = concept.get("prerequisites", [])
    next_concepts = concept.get("next_concepts", [])
    quiz_topics = concept.get("quiz_topics", [])
    difficulty = concept.get("difficulty", 1)
    subject = concept.get("subject", "")

    diff_label = {1: "입문", 2: "기초", 3: "중급", 4: "심화"}.get(difficulty, "중급")

    lines = [
        f"[{topic}]",
        f"  과목: {subject} / 난이도: {diff_label}",
    ]

    if prerequisites:
        lines.append(f"  선행 개념: {', '.join(prerequisites)}")

    if quiz_topics:
        lines.append(f"  핵심 학습 포인트: {', '.join(quiz_topics[:5])}")

    if next_concepts:
        lines.append(f"  다음 학습 추천: {', '.join(next_concepts[:3])}")

    return "\n".join(lines)


def get_all_subjects() -> List[str]:
    """
    개념 맵에 등록된 모든 과목 목록을 반환합니다.
    """
    concepts = _load_concept_map()
    subjects = set()

    for concept in concepts.values():
        subject = concept.get("subject", "")
        if subject:
            subjects.add(subject)

    return sorted(subjects)


# ──────────────────────────────────────────────
# 테스트
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("📚 개념 맵 테스트")
    print("=" * 60)

    # 1. 역전파 선행 개념 조회
    print("\n[역전파 선행 개념 (depth=2)]")
    prerequisites = get_prerequisites("역전파", depth=2)
    print(prerequisites)

    # 2. 개념 요약
    print("\n[RAG 개념 요약]")
    print(get_concept_summary("RAG"))

    # 3. 취약 주제 기반 학습 순서 추천
    print("\n[취약 주제 기반 학습 순서 추천]")
    fake_weak_topics = [
        {"topic": "역전파", "weakness_rate": 75.0, "weakness_type": "반복 오답"},
        {"topic": "GAN", "weakness_rate": 60.0, "weakness_type": "이해 부족"},
    ]
    print(recommend_study_order(fake_weak_topics))

    # 4. 퀴즈 세부 주제
    print("\n[강화학습 퀴즈 세부 주제]")
    print(get_related_quiz_topics("강화학습"))

    # 5. 전체 과목 목록
    print("\n[등록된 과목 목록]")
    print(get_all_subjects())