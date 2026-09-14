"""
Tool 및 Sub-Agent 모듈화 예시

이 파일은 새로운 Tool과 Agent를 확장할 때의 템플릿을 제시합니다.
- 사용자 프로필 관리 도구
- 학습 추천 도구

실제 구현 시 이 패턴을 따라 새로운 도구와 에이전트를 추가하면 됩니다.
"""

from typing import Optional, Dict, List, Any
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from enum import Enum
import json
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════
# 1. 데이터 모델/스키마
# ═══════════════════════════════════════════════════════════════════════════

class DifficultyLevel(str, Enum):
    """난이도 레벨"""
    BEGINNER = "beginner"        # 초급
    INTERMEDIATE = "intermediate"  # 중급
    ADVANCED = "advanced"         # 고급


class UserProfile(BaseModel):
    """사용자 프로필 데이터 스키마"""
    user_id: str = Field(..., description="사용자 고유 ID")
    name: str = Field(..., description="사용자 이름")
    grade: int = Field(..., description="학년 (1-4)")
    major: str = Field(..., description="전공/학과")
    
    # 학습 진행 상황
    current_level: DifficultyLevel = Field(default=DifficultyLevel.BEGINNER, description="현재 난이도 수준")
    subjects_enrolled: List[str] = Field(default_factory=list, description="수강 중인 과목 목록")
    subjects_completed: List[str] = Field(default_factory=list, description="완료한 과목 목록")
    
    # 성적/평가
    total_quizzes_taken: int = Field(default=0, description="총 퀴즈 수")
    average_score: float = Field(default=0.0, description="평균 점수 (0-100)")
    weak_topics: List[str] = Field(default_factory=list, description="약점 주제 목록")
    strong_topics: List[str] = Field(default_factory=list, description="강점 주제 목록")
    
    # 메타데이터
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(), description="프로필 생성일")
    last_active: str = Field(default_factory=lambda: datetime.now().isoformat(), description="마지막 활동일")


class QuizResult(BaseModel):
    """퀴즈 결과 데이터 스키마"""
    quiz_id: str
    user_id: str
    subject: str
    topic: str
    score: float  # 0-100
    correct_count: int
    total_questions: int
    difficulty: DifficultyLevel
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class LearningRecommendation(BaseModel):
    """학습 추천 데이터 스키마"""
    user_id: str
    recommended_topics: List[str] = Field(..., description="추천 주제 목록")
    reasoning: str = Field(..., description="추천 이유")
    difficulty_level: DifficultyLevel = Field(..., description="추천 난이도")
    estimated_time_minutes: int = Field(..., description="예상 학습 시간 (분)")
    priority: str = Field(default="medium", description="우선순위: high/medium/low")


# ═══════════════════════════════════════════════════════════════════════════
# 2. 사용자 프로필 관리 Tool
# ═══════════════════════════════════════════════════════════════════════════

class UserProfileManager:
    """
    사용자 프로필을 관리하는 클래스
    
    실제 구현 시:
    - SQLAlchemy + PostgreSQL로 영구 저장
    - 또는 MongoDB 같은 NoSQL 사용
    - 또는 간단히 JSON 파일로 저장
    
    현재는 인메모리 딕셔너리로 시뮬레이션
    """
    
    def __init__(self):
        """프로필 매니저 초기화"""
        self._profiles: Dict[str, UserProfile] = {}  # user_id → UserProfile
    
    def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        """
        사용자 프로필 조회
        
        Args:
            user_id: 사용자 ID
            
        Returns:
            UserProfile 객체 또는 None
        """
        return self._profiles.get(user_id)
    
    def create_user_profile(
        self,
        user_id: str,
        name: str,
        grade: int,
        major: str
    ) -> UserProfile:
        """
        새 사용자 프로필 생성
        
        Args:
            user_id: 사용자 ID
            name: 사용자 이름
            grade: 학년 (1-4)
            major: 전공/학과
            
        Returns:
            생성된 UserProfile 객체
        """
        profile = UserProfile(
            user_id=user_id,
            name=name,
            grade=grade,
            major=major
        )
        self._profiles[user_id] = profile
        return profile
    
    def update_user_level(
        self,
        user_id: str,
        new_level: DifficultyLevel
    ) -> bool:
        """
        사용자의 난이도 수준 업데이트
        
        Args:
            user_id: 사용자 ID
            new_level: 새로운 난이도 레벨
            
        Returns:
            성공 여부
        """
        if user_id in self._profiles:
            self._profiles[user_id].current_level = new_level
            self._profiles[user_id].last_active = datetime.now().isoformat()
            return True
        return False
    
    def add_weak_topic(self, user_id: str, topic: str) -> bool:
        """
        약점 주제 추가
        
        Args:
            user_id: 사용자 ID
            topic: 주제명
            
        Returns:
            성공 여부
        """
        if user_id in self._profiles:
            if topic not in self._profiles[user_id].weak_topics:
                self._profiles[user_id].weak_topics.append(topic)
            self._profiles[user_id].last_active = datetime.now().isoformat()
            return True
        return False
    
    def update_quiz_results(
        self,
        user_id: str,
        quiz_result: QuizResult
    ) -> bool:
        """
        퀴즈 결과로 프로필 업데이트
        
        Args:
            user_id: 사용자 ID
            quiz_result: 퀴즈 결과
            
        Returns:
            성공 여부
        """
        if user_id not in self._profiles:
            return False
        
        profile = self._profiles[user_id]
        profile.total_quizzes_taken += 1
        
        # 평균 점수 업데이트
        total_score = (profile.average_score * (profile.total_quizzes_taken - 1)) + quiz_result.score
        profile.average_score = total_score / profile.total_quizzes_taken
        
        # 난이도 조정 (평균 점수 기반)
        if profile.average_score >= 80 and profile.current_level != DifficultyLevel.ADVANCED:
            profile.current_level = DifficultyLevel.ADVANCED
        elif profile.average_score < 50 and profile.current_level != DifficultyLevel.BEGINNER:
            profile.current_level = DifficultyLevel.BEGINNER
        
        # 약점/강점 업데이트
        if quiz_result.score < 60 and quiz_result.topic not in profile.weak_topics:
            profile.weak_topics.append(quiz_result.topic)
        elif quiz_result.score >= 80 and quiz_result.topic not in profile.strong_topics:
            profile.strong_topics.append(quiz_result.topic)
        
        profile.last_active = datetime.now().isoformat()
        return True


# Orchestrator에서 사용할 Tool 함수
user_profile_manager = UserProfileManager()  # 싱글톤 인스턴스


@tool
def get_user_profile(user_id: str) -> str:
    """
    사용자 프로필 조회
    
    Args:
        user_id: 조회할 사용자 ID
        
    Returns:
        사용자 프로필 정보 (JSON 형식)
        
    Example:
        >>> get_user_profile("STU001")
        '{"user_id": "STU001", "name": "김학생", "grade": 2, ...}'
    """
    profile = user_profile_manager.get_user_profile(user_id)
    if profile is None:
        return f"사용자 {user_id}의 프로필을 찾을 수 없습니다."
    return profile.model_dump_json(indent=2)


@tool
def update_user_level(user_id: str, new_level: str) -> str:
    """
    사용자의 학습 난이도 수준 업데이트
    
    이 Tool은 사용자의 최근 평가 결과나 Orchestrator의 판단에 따라
    자동으로 난이도를 조정하는 데 사용됩니다.
    
    Args:
        user_id: 사용자 ID
        new_level: 새로운 난이도 ("beginner", "intermediate", "advanced")
        
    Returns:
        업데이트 결과 메시지
        
    Example:
        >>> update_user_level("STU001", "intermediate")
        '사용자 STU001의 난이도를 intermediate으로 업데이트했습니다.'
    """
    try:
        level_enum = DifficultyLevel(new_level)
        success = user_profile_manager.update_user_level(user_id, level_enum)
        if success:
            return f"✅ 사용자 {user_id}의 난이도를 {new_level}으로 업데이트했습니다."
        else:
            return f"❌ 사용자 {user_id}를 찾을 수 없습니다."
    except ValueError:
        return f"❌ 유효하지 않은 난이도입니다. 선택 가능한 값: beginner, intermediate, advanced"


# ═══════════════════════════════════════════════════════════════════════════
# 3. 학습 추천 Tool
# ═══════════════════════════════════════════════════════════════════════════

class LearningRecommendationEngine:
    """
    사용자의 약점과 학습 진도를 분석하여 맞춤형 학습 경로를 추천하는 엔진
    
    추천 로직:
    1. 사용자의 약점 주제 확인
    2. 학습 이력과 난이도 수준 분석
    3. 최적의 학습 순서 결정 (쉬운 것부터 차근차근)
    4. 예상 학습 시간 계산
    """
    
    def __init__(self, user_profile_manager: UserProfileManager):
        """
        Args:
            user_profile_manager: UserProfileManager 인스턴스
        """
        self.profile_manager = user_profile_manager
    
    def recommend_learning_path(self, user_id: str) -> Optional[LearningRecommendation]:
        """
        사용자에게 맞춤형 학습 경로 추천
        
        Args:
            user_id: 사용자 ID
            
        Returns:
            LearningRecommendation 객체 또는 None
        """
        profile = self.profile_manager.get_user_profile(user_id)
        if profile is None:
            return None
        
        # 약점 주제 기반 추천
        if profile.weak_topics:
            recommended_topics = profile.weak_topics[:3]  # 상위 3개 약점
            reasoning = f"최근 평가에서 약점으로 파악된 주제: {', '.join(recommended_topics)}"
        else:
            # 약점이 없으면 강점 심화 추천
            recommended_topics = profile.strong_topics[:2] if profile.strong_topics else ["기초 개념"]
            reasoning = "현재 수준의 다음 단계 학습을 추천합니다."
        
        # 난이도 결정
        difficulty = profile.current_level
        
        # 예상 학습 시간 (주제당 30분 기본)
        estimated_time = len(recommended_topics) * 30
        
        # 우선순위 결정
        if profile.average_score < 50:
            priority = "high"
        elif profile.average_score < 70:
            priority = "medium"
        else:
            priority = "low"
        
        return LearningRecommendation(
            user_id=user_id,
            recommended_topics=recommended_topics,
            reasoning=reasoning,
            difficulty_level=difficulty,
            estimated_time_minutes=estimated_time,
            priority=priority
        )


# Orchestrator에서 사용할 Tool 함수
learning_engine = LearningRecommendationEngine(user_profile_manager)


@tool
def recommend_learning_path(user_id: str) -> str:
    """
    사용자의 학습 수준과 약점을 기반으로 맞춤형 학습 경로 추천
    
    이 Tool은 사용자의 프로필을 분석하여:
    1. 약점 주제 파악
    2. 최적 난이도 결정
    3. 추천 주제와 학습 시간 제시
    
    Args:
        user_id: 사용자 ID
        
    Returns:
        학습 추천 정보 (JSON 형식)
        
    Example:
        >>> recommend_learning_path("STU001")
        '{"recommended_topics": ["Gradient Descent", "Backpropagation"], 
           "reasoning": "최근 평가에서 약점으로 파악된 주제...",
           "difficulty_level": "intermediate",
           "estimated_time_minutes": 60,
           "priority": "high"}'
    """
    recommendation = learning_engine.recommend_learning_path(user_id)
    if recommendation is None:
        return f"❌ 사용자 {user_id}의 프로필을 찾을 수 없습니다. 먼저 프로필을 생성해주세요."
    
    return recommendation.model_dump_json(indent=2)


@tool
def get_weak_topics_summary(user_id: str) -> str:
    """
    사용자의 약점 주제를 요약하여 반환
    
    학습 진단 시스템에서 사용자가 어떤 분야에서 어려움을 겪고 있는지
    빠르게 파악하기 위해 사용합니다.
    
    Args:
        user_id: 사용자 ID
        
    Returns:
        약점 주제 요약 문자열
        
    Example:
        >>> get_weak_topics_summary("STU001")
        '사용자 STU001의 약점 주제: Gradient Descent (60점), 
         Backpropagation (55점) - 최근 3회 평가 기반'
    """
    profile = user_profile_manager.get_user_profile(user_id)
    if profile is None:
        return f"❌ 사용자 {user_id}의 프로필을 찾을 수 없습니다."
    
    if not profile.weak_topics:
        return f"✅ 사용자 {user_id}는 약점 주제가 없습니다. 우수한 학습 성과입니다!"
    
    weak_summary = ", ".join(profile.weak_topics)
    return f"📊 사용자 {user_id}의 약점 주제: {weak_summary}\n평균 점수: {profile.average_score:.1f}/100"


# ═══════════════════════════════════════════════════════════════════════════
# 4. Sub-Agent 기본 클래스 (확장 템플릿)
# ═══════════════════════════════════════════════════════════════════════════

class BaseAgent:
    """
    모든 Sub-Agent가 상속해야 하는 기본 클래스
    
    새로운 Sub-Agent를 만들 때:
    1. 이 클래스를 상속
    2. system_prompt 커스터마이징
    3. run() 메서드 구현
    """
    
    def __init__(self, name: str, agent_type: str):
        """
        Args:
            name: 에이전트 이름
            agent_type: 에이전트 타입 (DIAGNOSTIC, LEARNER_MODEL, etc.)
        """
        self.name = name
        self.agent_type = agent_type
        self.system_prompt = self._get_default_prompt()
    
    def _get_default_prompt(self) -> str:
        """기본 시스템 프롬프트 반환 (서브클래스에서 오버라이드)"""
        return f"""You are a {self.agent_type} AI Agent.
Your role is to assist in the learning process."""
    
    def run(
        self,
        user_input: str,
        user_profile: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Any]] = None
    ) -> str:
        """
        에이전트 실행
        
        Args:
            user_input: 사용자 입력
            user_profile: 사용자 프로필 (선택)
            tools: 에이전트가 사용할 수 있는 tools 목록
            
        Returns:
            에이전트의 응답
        """
        raise NotImplementedError("Subclass must implement run() method")


class LearnerModelAgent(BaseAgent):
    """
    학습자 모델 분석 에이전트 구현 예시
    
    역할:
    - 사용자의 학습 수준 파악
    - 약점/강점 분석
    - 개인별 학습 패턴 분석
    """
    
    def __init__(self):
        super().__init__(
            name="LearnerModelAgent",
            agent_type="LEARNER_MODEL"
        )
    
    def _get_default_prompt(self) -> str:
        return """You are a Learner Model AI Agent specialized in analyzing student profiles.
Your responsibilities:
1. Analyze student learning history and performance
2. Identify strengths and weaknesses
3. Predict optimal learning difficulty level
4. Provide personalized learning insights

Always respond in KOREAN. Base your analysis ONLY on provided data."""
    
    def run(
        self,
        user_input: str,
        user_profile: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Any]] = None
    ) -> str:
        """
        학습자 분석 에이전트 실행
        
        Args:
            user_input: 사용자 질문
            user_profile: 사용자 프로필
            tools: 사용 가능한 tools
            
        Returns:
            분석 결과
        """
        # 실제 구현: LLM 호출 + tools 사용
        if user_profile is None:
            return f"❌ 사용자 프로필이 필요합니다. 먼저 프로필을 생성해주세요."
        
        analysis = f"""
        📊 학습자 모델 분석 결과 (예시)
        
        사용자: {user_profile.get('name', 'Unknown')}
        현재 수준: {user_profile.get('current_level', 'N/A')}
        평균 점수: {user_profile.get('average_score', 'N/A')}/100
        
        약점 주제: {', '.join(user_profile.get('weak_topics', []))}
        강점 주제: {', '.join(user_profile.get('strong_topics', []))}
        
        [권장사항]
        - 약점 주제에 대한 심화 학습 필요
        - 현재 난이도에서 안정화된 후 상위 레벨 도전 추천
        """
        
        return analysis


# ═══════════════════════════════════════════════════════════════════════════
# 5. 테스트 및 사용 예시
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*70)
    print("Tool 및 Agent 모듈화 예시 - 테스트")
    print("="*70 + "\n")
    
    # 1. 사용자 프로필 생성
    print("[1] 사용자 프로필 생성\n")
    profile = user_profile_manager.create_user_profile(
        user_id="STU001",
        name="김학생",
        grade=2,
        major="인공지능학과"
    )
    print(f"✅ 프로필 생성: {profile.model_dump_json(indent=2)}\n")
    
    # 2. 사용자 프로필 조회 (Tool)
    print("[2] 사용자 프로필 조회 Tool 호출\n")
    result = get_user_profile("STU001")
    print(f"결과:\n{result}\n")
    
    # 3. 약점 추가
    print("[3] 약점 주제 추가\n")
    user_profile_manager.add_weak_topic("STU001", "Gradient Descent")
    user_profile_manager.add_weak_topic("STU001", "Backpropagation")
    print("✅ 약점 추가 완료\n")
    
    # 4. 약점 요약 (Tool)
    print("[4] 약점 요약 Tool 호출\n")
    summary = get_weak_topics_summary("STU001")
    print(f"결과:\n{summary}\n")
    
    # 5. 학습 경로 추천 (Tool)
    print("[5] 학습 경로 추천 Tool 호출\n")
    recommendation = recommend_learning_path("STU001")
    print(f"결과:\n{recommendation}\n")
    
    # 6. 학습자 모델 에이전트 실행
    print("[6] 학습자 모델 에이전트 실행\n")
    agent = LearnerModelAgent()
    profile_dict = user_profile_manager.get_user_profile("STU001").model_dump()
    analysis = agent.run(
        user_input="내 학습 수준을 분석해줄래?",
        user_profile=profile_dict
    )
    print(f"결과:\n{analysis}\n")
    
    print("="*70)
    print("✅ 테스트 완료")
    print("="*70)
