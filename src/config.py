"""
config.py - AI Tutor 프로젝트 공통 설정 파일

역할:
1. 개발/운영 모드 설정
2. LLM 모델명 및 temperature 중앙 관리
3. DB 경로 중앙 관리
4. debug_print 공통 함수 제공
"""

import os


# ──────────────────────────────────────────────
# 1. 프로젝트 경로 설정
# ──────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(BASE_DIR)

USER_DB_PATH = os.path.join(BASE_DIR, "user_data.db")


# ──────────────────────────────────────────────
# 2. 개발 모드 설정
# ──────────────────────────────────────────────

# True  : Orchestrator 진행 로그 출력
# False : 사용자 답변만 깔끔하게 출력
DEV_MODE = True


def debug_print(message: str):
    """
    개발 모드일 때만 로그를 출력합니다.
    """
    if DEV_MODE:
        print(message)


# ──────────────────────────────────────────────
# 3. LLM 설정
# ──────────────────────────────────────────────

# Orchestrator / 의도분류 / 일반 답변 생성용 LLM
LLM_MODEL = "qwen2.5:32b"
LLM_TEMPERATURE = 0

# 퀴즈 생성용 LLM
QUIZ_LLM_MODEL = "qwen2.5:32b"
QUIZ_LLM_TEMPERATURE = 0.2


# ──────────────────────────────────────────────
# 4. 기타 설정
# ──────────────────────────────────────────────

DEFAULT_STUDENT_ID = "S001"
# ──────────────────────────────────────────────
# 5. 경로 설정
# ──────────────────────────────────────────────
CHROMA_DB_PATH = os.path.join(PROJECT_ROOT, "chroma_db")
DATA_PATH = os.path.join(PROJECT_ROOT, "data")

# ──────────────────────────────────────────────
# 6. 임베딩 설정
# ──────────────────────────────────────────────
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
EMBEDDING_DEVICE = "cpu"
RETRIEVER_K = 10
