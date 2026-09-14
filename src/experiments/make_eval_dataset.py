import json
from pathlib import Path

dataset = [
    # COURSE_SEARCH / RAG 답변
    {
        "id": "rag_001",
        "question": "RAG 프로세스 단계별로 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Document Loader", "Text Splitter", "Embedding", "Vector DB", "Retriever", "LLM"]
    },
    {
        "id": "rag_002",
        "question": "Embedding이 RAG에서 왜 필요한지 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Embedding", "vector", "similarity", "검색"]
    },
    {
        "id": "rag_003",
        "question": "Vector DB가 RAG에서 하는 역할이 뭐야?",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Vector DB", "embedding", "similarity", "retrieval"]
    },
    {
        "id": "rag_004",
        "question": "Retriever와 Generator의 차이를 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Retriever", "Generator", "검색", "생성"]
    },
    {
        "id": "rag_005",
        "question": "Text Splitter가 필요한 이유를 알려줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Text Splitter", "chunk", "문서 분할"]
    },
    {
        "id": "rag_006",
        "question": "Prompt Augmentation이 뭔지 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Prompt", "context", "augmentation", "검색 결과"]
    },
    {
        "id": "rag_007",
        "question": "RAG가 일반 LLM 답변보다 좋은 점이 뭐야?",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["RAG", "외부 지식", "근거", "환각"]
    },
    {
        "id": "rag_008",
        "question": "RAG에서 chunk 크기가 중요한 이유를 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["chunk", "검색 정확도", "context"]
    },
    {
        "id": "rag_009",
        "question": "Pre-retrieval 단계에서 하는 작업을 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["pre-retrieval", "query", "embedding", "검색 전 처리"]
    },
    {
        "id": "rag_010",
        "question": "RAG에서 검색 결과가 답변에 어떻게 반영되는지 알려줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["검색 결과", "context", "LLM", "답변 생성"]
    },

    # 강화학습 / 수업자료 검색
    {
        "id": "rl_001",
        "question": "강화학습에서 Agent와 Environment의 관계를 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Agent", "Environment", "Action", "Reward"]
    },
    {
        "id": "rl_002",
        "question": "Q-learning과 SARSA의 차이를 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Q-learning", "SARSA", "off-policy", "on-policy"]
    },
    {
        "id": "rl_003",
        "question": "Exploration과 Exploitation의 차이를 알려줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Exploration", "Exploitation", "epsilon"]
    },
    {
        "id": "rl_004",
        "question": "Value Function과 Q Function의 차이가 뭐야?",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Value Function", "Q Function", "state", "action"]
    },
    {
        "id": "rl_005",
        "question": "MDP의 구성요소를 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["MDP", "state", "action", "transition", "reward"]
    },

    # 생성모델 / 수업자료 검색
    {
        "id": "gen_001",
        "question": "VAE의 latent space가 어떤 의미인지 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["VAE", "latent space", "encoder", "decoder"]
    },
    {
        "id": "gen_002",
        "question": "GAN에서 Generator와 Discriminator의 역할을 설명해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["GAN", "Generator", "Discriminator"]
    },
    {
        "id": "gen_003",
        "question": "Diffusion 모델의 denoising 과정이 뭐야?",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Diffusion", "noise", "denoising"]
    },
    {
        "id": "gen_004",
        "question": "VAE와 GAN의 차이를 비교해줘",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["VAE", "GAN", "비교", "latent"]
    },
    {
        "id": "gen_005",
        "question": "Stable Diffusion에서 CFG scale이 어떤 역할을 해?",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["Stable Diffusion", "CFG", "guidance"]
    },

    # QUIZ_GENERATION
    {
        "id": "quiz_001",
        "question": "RAG 프로세스 관련 퀴즈 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["문제", "보기", "정답", "해설"]
    },
    {
        "id": "quiz_002",
        "question": "강화학습 퀴즈 3개 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["강화학습", "퀴즈", "객관식"]
    },
    {
        "id": "quiz_003",
        "question": "VAE GAN Diffusion 비교 문제 내줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["VAE", "GAN", "Diffusion", "퀴즈"]
    },
    {
        "id": "quiz_004",
        "question": "Embedding에 대한 객관식 문제 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["Embedding", "객관식", "문제"]
    },
    {
        "id": "quiz_005",
        "question": "Q-learning 관련 문제 출제해줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["Q-learning", "문제", "정답"]
    },
    {
        "id": "quiz_006",
        "question": "RAG 복습 문제 더 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["RAG", "복습", "문제"]
    },
    {
        "id": "quiz_007",
        "question": "생성형 AI 관련 퀴즈를 내줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["생성형 AI", "퀴즈"]
    },
    {
        "id": "quiz_008",
        "question": "벡터 데이터베이스에 대한 문제 하나 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["Vector DB", "문제"]
    },
    {
        "id": "quiz_009",
        "question": "정책 반복과 가치 반복 비교 퀴즈 만들어줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["policy iteration", "value iteration", "quiz"]
    },
    {
        "id": "quiz_010",
        "question": "Diffusion 모델에 대한 객관식 퀴즈 생성해줘",
        "expected_intent": "QUIZ_GENERATION",
        "task_type": "QUIZ_GENERATION",
        "keywords": ["Diffusion", "객관식", "퀴즈"]
    },

    # LEARNING_PATH / 추천
    {
        "id": "learn_001",
        "question": "취약 주제 기반 복습 추천해줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["취약 주제", "복습", "추천"]
    },
    {
        "id": "learn_002",
        "question": "강화학습 공부 순서 추천해줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["강화학습", "공부 순서", "추천"]
    },
    {
        "id": "learn_003",
        "question": "RAG를 이해하려면 어떤 개념부터 공부해야 해?",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["RAG", "선행 개념", "공부"]
    },
    {
        "id": "learn_004",
        "question": "내가 틀린 주제 위주로 복습 계획 세워줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["틀린 주제", "복습 계획"]
    },
    {
        "id": "learn_005",
        "question": "생성 모델을 공부하는 순서를 알려줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["생성 모델", "학습 순서"]
    },
    {
        "id": "learn_006",
        "question": "VAE를 잘 이해하려면 어떤 개념을 먼저 봐야 해?",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["VAE", "선행 개념"]
    },
    {
        "id": "learn_007",
        "question": "RAG 프로세스가 약한데 복습 방향 알려줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["RAG", "복습 방향"]
    },
    {
        "id": "learn_008",
        "question": "퀴즈에서 많이 틀린 개념을 중심으로 공부법 추천해줘",
        "expected_intent": "LEARNING_PATH",
        "task_type": "LEARNING_PATH",
        "keywords": ["퀴즈", "틀린 개념", "공부법"]
    },

    # PROFILE_QUERY / 통계
    {
        "id": "profile_001",
        "question": "내 학습 통계 보여줘",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["학습 통계", "정확도", "취약 주제"]
    },
    {
        "id": "profile_002",
        "question": "내 평균 정확도 알려줘",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["평균 정확도", "정답률"]
    },
    {
        "id": "profile_003",
        "question": "내 취약 주제가 뭐야?",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["취약 주제"]
    },
    {
        "id": "profile_004",
        "question": "내가 푼 퀴즈 기록 확인해줘",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["퀴즈 기록", "정답", "오답"]
    },
    {
        "id": "profile_005",
        "question": "지금까지 몇 문제 풀었어?",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["총 퀴즈", "문제 수"]
    },

    # GENERAL_HELP / 일반 구현 질문
    {
        "id": "general_001",
        "question": "Streamlit에서 사이드바 버튼을 예쁘게 정리하려면 어떻게 해야 해?",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["Streamlit", "sidebar", "button"]
    },
    {
        "id": "general_002",
        "question": "Python에서 JSON 파일을 읽고 저장하는 방법 알려줘",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["Python", "JSON", "open", "json.dump"]
    },
    {
        "id": "general_003",
        "question": "로봇팔로 박스를 집어서 컨베이어에 올리는 시스템을 만들려면 어떻게 설계해야 해?",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["로봇팔", "컨베이어", "설계"]
    },
    {
        "id": "general_004",
        "question": "VSCode에서 Python 가상환경을 선택하는 방법 알려줘",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["VSCode", "Python", "가상환경"]
    },
    {
        "id": "general_005",
        "question": "Ollama 서버가 connection refused가 뜨면 어떻게 해결해?",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["Ollama", "connection refused", "serve"]
    },
    {
        "id": "general_006",
        "question": "PPT 발표자료에서 아키텍처 다이어그램은 어떻게 구성하면 좋아?",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["PPT", "아키텍처", "다이어그램"]
    },
    {
        "id": "general_007",
        "question": "Python 코드에서 함수가 너무 길 때 어떻게 리팩토링하면 좋아?",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["Python", "refactoring", "function"]
    },
    {
        "id": "general_008",
        "question": "LangSmith로 모델 평가 결과를 비교하는 방법 알려줘",
        "expected_intent": "GENERAL_HELP",
        "task_type": "GENERAL_HELP",
        "keywords": ["LangSmith", "evaluation", "model comparison"]
    },

    # 애매한 질문 / intent 분류 확인용
    {
        "id": "ambiguous_001",
        "question": "통계",
        "expected_intent": "COURSE_SEARCH",
        "task_type": "COURSE_SEARCH",
        "keywords": ["통계"]
    },
    {
        "id": "ambiguous_002",
        "question": "내 통계",
        "expected_intent": "PROFILE_QUERY",
        "task_type": "PROFILE_QUERY",
        "keywords": ["내 통계", "학습 기록"]
    }
]

out_path = Path("src/experiments/eval_dataset_ai_tutor_50.json")
out_path.parent.mkdir(parents=True, exist_ok=True)

with out_path.open("w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"saved: {out_path}")
print(f"count: {len(dataset)}")
