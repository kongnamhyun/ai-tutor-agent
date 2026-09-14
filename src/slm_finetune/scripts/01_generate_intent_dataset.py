"""
01_generate_intent_dataset.py
Intent 분류용 학습 데이터셋을 자동 생성합니다.

실행 예시:
    python scripts/01_generate_intent_dataset.py

출력:
    - data/train_intent.jsonl (70% 샘플)
    - data/valid_intent.jsonl (15% 샘플)
    - data/test_intent.jsonl (15% 샘플)

각 샘플은 JSONL 형식으로 다음 구조를 가집니다:
{
    "instruction": "사용자 질문을 AI Tutor의 intent JSON으로 분류하세요.",
    "input": "사용자 질문",
    "output": "{\"intent\":\"...\",\"topic\":\"...\",\"topic_source\":\"...\",\"needs_clarification\":\"...\"}"
}
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any

# Random seed 고정
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# 프로젝트 루트 경로
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Intent 데이터셋 템플릿
INTENT_DATASET = [
    # COURSE_SEARCH: 수업자료 기반 개념 설명
    {
        "input": "강화학습이란 뭐야?",
        "intent": "COURSE_SEARCH",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "DQN 알고리즘 설명해줘",
        "intent": "COURSE_SEARCH",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "정책 경사법이 뭔가요?",
        "intent": "COURSE_SEARCH",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "Actor-Critic 방식 설명",
        "intent": "COURSE_SEARCH",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "신경망에서 역전파(Backpropagation)가 뭐야?",
        "intent": "COURSE_SEARCH",
        "topic": "Deep Learning",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "CNN 구조 알려줘",
        "intent": "COURSE_SEARCH",
        "topic": "Deep Learning",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "Transformer 모델이 뭐지?",
        "intent": "COURSE_SEARCH",
        "topic": "자연어처리",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "Attention mechanism 설명해줄래?",
        "intent": "COURSE_SEARCH",
        "topic": "자연어처리",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "BERT 모델 어떻게 동작하는지 알고 싶어",
        "intent": "COURSE_SEARCH",
        "topic": "자연어처리",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "머신러닝에서 오버피팅이 뭔가요?",
        "intent": "COURSE_SEARCH",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "RAG 단계별로 설명해줘",
        "intent": "COURSE_SEARCH",
        "topic": "RAG",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "최근 학습 주제: RAG\n사용자 질문: 로더랑 스플릿터 더 자세히 알려줘",
        "intent": "COURSE_SEARCH",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "K-means 알고리즘 원리 설명",
        "intent": "COURSE_SEARCH",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "의사결정나무가 뭐야?",
        "intent": "COURSE_SEARCH",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "확률분포 뭐가 있어?",
        "intent": "COURSE_SEARCH",
        "topic": "인공지능수학심화",
        "topic_source": "explicit",
        "needs_clarification": False
    },

    # GENERAL_HELP: 일반 구현 조언, 프로젝트 구현 방법
    {
        "input": "파이썬에서 리스트 정렬하려면?",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "클래스 상속 어떻게 하는거야?",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "딕셔너리 순회하는 방법 알려줘",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "numpy 배열 연산 예시 보여줘",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "pandas DataFrame 필터링 어떻게?",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "선형식계 어떻게 푸는거야?",
        "intent": "GENERAL_HELP",
        "topic": "인공지능수학심화",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "행렬 곱셈 방법 설명해",
        "intent": "GENERAL_HELP",
        "topic": "인공지능수학심화",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "파이썬 함수 정의하는 법",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "Exception 처리 어떻게 하지?",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "파이썬 모듈 import 하는 방법",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },

    # QUIZ: 퀴즈 생성 요청
    {
        "input": "강화학습 관련 퀴즈 여러개 만들어줘",
        "intent": "QUIZ",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "Deep Learning 어려운 문제 3개 줄래?",
        "intent": "QUIZ",
        "topic": "Deep Learning",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "자연어처리 관련 퀴즈 5개",
        "intent": "QUIZ",
        "topic": "자연어처리",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "기계학습 퀴즈 있어?",
        "intent": "QUIZ",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "수학 문제 만들어줘",
        "intent": "QUIZ",
        "topic": "인공지능수학심화",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "오늘의 퀴즈 부탁해",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "쉬운 퀴즈 5개",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "어제 배운 내용 복습 문제",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": True
    },
    {
        "input": "지난번 같은 주제로 다른 문제",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "previous_quiz",
        "needs_clarification": False
    },
    {
        "input": "퀴즈 도와줘",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },

    # GRADING: 정답 제출/채점
    {
        "input": "1",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "정답은 2번",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "3",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "답: 4번",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "내 대답: DQN",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "2번이 정답인 것 같아",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "1 2 3 4 중 뭐가 맞아?",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },

    # LEARNING: 학습 순서, 공부 전략 추천
    {
        "input": "오늘 공부 뭐부터 하면 좋을까?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "퀴즈에서 틀린 주제 기준으로 공부 순서 추천해줘",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "previous_quiz",
        "needs_clarification": False
    },
    {
        "input": "어떤 과목부터 시작해야 하나?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "공부 계획 세워줄래?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "약점 집중 학습 추천",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "어디부터 시작?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "남은 시간에 뭘 공부할까?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": True
    },
    {
        "input": "학습 난이도 조절해줘",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },

    # PROFILE: 학습 통계, 내 기록 조회
    {
        "input": "내 학습 통계 보여줘",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "지난주 성적 어때?",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "내가 풀어본 퀴즈",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "학습 진도 어디까지?",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "내 정확도는?",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "이번 달 공부시간",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "어떤 주제 잘하고 어떤 거 못해?",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "내 성과 리포트",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },

    # POLICY_SEARCH: 졸업요건, 학교 규정, 이수학점
    {
        "input": "졸업요건 알려줘",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "전선 몇 학점 들어야 해?",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "학사학위 요구사항",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "캡스톤 신청 언제까지?",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "학사 규정 알아야 할 거",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "필수과목 뭐야?",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },

    # FEEDBACK: 이전 답변 수정/불만/오류 지적
    {
        "input": "아까 설명 이상한데 다시 해줘",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "이건 틀렸어",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "이전 설명이 명확하지 않았어",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "다시 더 간단하게 설명해줄래?",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "이 퀴즈 오류 있는 것 같아",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_quiz",
        "needs_clarification": False
    },
    {
        "input": "예시가 틀렸어",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "이 풀이 과정 뭐가 잘못됐어?",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "내 답안 피드백 줘",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_quiz",
        "needs_clarification": False
    },

    # 추가 샘플들 (다양한 표현)
    {
        "input": "리더암이랑 팔로우암 있는 로봇팔로 물건 집어서 박스에 넣으려면 어떻게 해야 해?",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "AI는 뭔가?",
        "intent": "COURSE_SEARCH",
        "topic": "인공지능 시스템",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "Q-Learning 예제 보여줄래?",
        "intent": "COURSE_SEARCH",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "SVM 어떻게 동작하는지 알고 싶어",
        "intent": "COURSE_SEARCH",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "GRU와 LSTM 차이점",
        "intent": "COURSE_SEARCH",
        "topic": "Deep Learning",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "자연어 전처리 방법들",
        "intent": "COURSE_SEARCH",
        "topic": "자연어처리",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "시계열 데이터 분석 방법",
        "intent": "COURSE_SEARCH",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "리스트 컴프리헨션 설명",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "Lambda 함수 사용법",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "Decorator 패턴",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "강화학습 어려운 문제",
        "intent": "QUIZ",
        "topic": "강화학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "기계학습 기본 개념 퀴즈",
        "intent": "QUIZ",
        "topic": "기계학습",
        "topic_source": "explicit",
        "needs_clarification": False
    },
    {
        "input": "프로그래밍 문제 만들어",
        "intent": "QUIZ",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "2",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "정답: A번",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "내일 뭐할까?",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "학습 계획 도와줘",
        "intent": "LEARNING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    # 다중 정답 GRADING 샘플
    {
        "input": "1 2 3",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "2 3 3",
        "intent": "GRADING",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    # PROFILE 확충
    {
        "input": "통계",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "내 통계",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "학습 통계 보여줘",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "지난달 최다 학습주제",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "지난 공부 몇 시간했어?",
        "intent": "PROFILE",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    # 애매한 GENERAL_HELP/LEARNING 샘플
    {
        "input": "도와줘",
        "intent": "GENERAL_HELP",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": True
    },
    {
        "input": "졸업까지 남은 학점",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "전공 필수과목 리스트",
        "intent": "POLICY_SEARCH",
        "topic": None,
        "topic_source": "none",
        "needs_clarification": False
    },
    {
        "input": "그 설명 이해가 안 돼",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
    {
        "input": "다시 한번 더 차근차근",
        "intent": "FEEDBACK",
        "topic": None,
        "topic_source": "previous_learning",
        "needs_clarification": False
    },
]

def create_samples(data_list: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """템플릿 데이터를 JSONL 포맷의 샘플로 변환"""
    samples = []
    
    instruction = """사용자 질문을 AI Tutor의 intent JSON으로 분류하세요.

반드시 아래 intent 중 하나만 사용하세요:
COURSE_SEARCH, GENERAL_HELP, QUIZ, GRADING, LEARNING, PROFILE, POLICY_SEARCH, FEEDBACK

각 intent의 의미:
- COURSE_SEARCH: 수업자료 기반 개념 설명, 강의 내용 질문
- GENERAL_HELP: 일반 구현 조언, 프로젝트 구현 방법, 코드 작성 도움
- QUIZ: 퀴즈 생성 요청
- GRADING: 정답 제출 또는 채점 요청
- LEARNING: 공부 순서, 학습 전략 추천
- PROFILE: 학습 통계, 학습 기록 조회
- POLICY_SEARCH: 졸업요건, 학칙, 이수학점, 학교 규정
- FEEDBACK: 이전 답변 수정 요청, 오류 지적, 다시 설명 요청

반드시 아래 JSON key만 출력하세요:
intent, topic, topic_source, needs_clarification

topic_source는 반드시 아래 중 하나만 사용하세요:
explicit, previous_learning, previous_quiz, none

설명 문장 없이 JSON만 출력하세요."""
    
    for item in data_list:
        # output JSON 생성
        output = {
            "intent": item["intent"],
            "topic": item["topic"],
            "topic_source": item["topic_source"],
            "needs_clarification": item["needs_clarification"]
        }
        
        sample = {
            "instruction": instruction,
            "input": item["input"],
            "output": json.dumps(output, ensure_ascii=False)
        }
        samples.append(sample)
    
    return samples

def split_train_valid_test(samples: List[Dict[str, str]], 
                          train_ratio: float = 0.7, 
                          valid_ratio: float = 0.15) -> tuple:
    """데이터를 train/valid/test로 분할 (70/15/15)"""
    total = len(samples)
    train_count = int(total * train_ratio)
    valid_count = int(total * valid_ratio)
    
    train_samples = samples[:train_count]
    valid_samples = samples[train_count:train_count + valid_count]
    test_samples = samples[train_count + valid_count:]
    
    return train_samples, valid_samples, test_samples

def save_jsonl(samples: List[Dict[str, str]], filepath: Path) -> None:
    """JSONL 파일로 저장"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

def main():
    print("🔄 Intent 분류 데이터셋 생성 중...")
    print(f"📊 총 {len(INTENT_DATASET)}개 샘플 생성")
    
    # 샘플 생성
    samples = create_samples(INTENT_DATASET)
    
    # 데이터 섞기
    random.shuffle(samples)
    
    # Train/Valid/Test 분할
    train_samples, valid_samples, test_samples = split_train_valid_test(samples)
    
    # 디렉토리 생성
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 파일 저장
    train_file = DATA_DIR / "train_intent.jsonl"
    valid_file = DATA_DIR / "valid_intent.jsonl"
    test_file = DATA_DIR / "test_intent.jsonl"
    
    save_jsonl(train_samples, train_file)
    save_jsonl(valid_samples, valid_file)
    save_jsonl(test_samples, test_file)
    
    # 결과 출력
    print(f"\n✅ 데이터셋 생성 완료!")
    print(f"  📁 Train: {train_file} ({len(train_samples)} samples)")
    print(f"  📁 Valid: {valid_file} ({len(valid_samples)} samples)")
    print(f"  📁 Test:  {test_file} ({len(test_samples)} samples)")
    print(f"\n✓ 데이터 분할 비율: Train {len(train_samples)}/{len(samples)} | Valid {len(valid_samples)}/{len(samples)} | Test {len(test_samples)}/{len(samples)}")

if __name__ == "__main__":
    main()
