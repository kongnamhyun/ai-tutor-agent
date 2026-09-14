import os
from typing import List, Optional, Dict, Any

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from config import CHROMA_DB_PATH, DATA_PATH, EMBEDDING_MODEL, EMBEDDING_DEVICE, RETRIEVER_K

# ──────────────────────────────────────────────
# 1. 경로 설정
# ──────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(BASE_DIR)
PROJECT_ROOT = os.path.dirname(SRC_DIR)

PERSIST_DIRECTORY = CHROMA_DB_PATH
DATA_DIRECTORY = DATA_PATH 


# ──────────────────────────────────────────────
# 2. Embedding 및 Vector DB 초기화
# ──────────────────────────────────────────────

embeddings = HuggingFaceEmbeddings(
    model_name="jhgan/ko-sroberta-multitask",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
    show_progress=False,
)

vector_db = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embeddings,
)

retriever = vector_db.as_retriever(search_kwargs={"k": 10})


# ──────────────────────────────────────────────
# 3. 과목명 자동 추출
# ──────────────────────────────────────────────

def get_subject_names() -> List[str]:
    """
    data 폴더 안에 있는 교과목 폴더명을 자동으로 읽어옵니다.
    """
    if not os.path.exists(DATA_DIRECTORY):
        return []

    subjects = []

    for name in os.listdir(DATA_DIRECTORY):
        path = os.path.join(DATA_DIRECTORY, name)

        if os.path.isdir(path):
            subjects.append(name)

    return sorted(subjects, key=len, reverse=True)


SUBJECT_NAMES = get_subject_names()


def extract_subject_from_query(query: str) -> Optional[str]:
    """
    사용자 질문 안에 data 폴더의 과목명이 포함되어 있는지 확인합니다.

    공백 차이도 허용합니다.
    예:
    - "강화학습 시험" -> "강화학습"
    - "강화 학습 시험" -> "강화학습"
    - "인공지능 시스템" -> "인공지능 시스템"
    - "인공지능시스템" -> "인공지능 시스템"
    """
    query_lower = query.lower()
    query_compact = query_lower.replace(" ", "")

    for subject in SUBJECT_NAMES:
        subject_lower = subject.lower()
        subject_compact = subject_lower.replace(" ", "")

        if subject_lower in query_lower:
            return subject

        if subject_compact in query_compact:
            return subject

    return None


# ──────────────────────────────────────────────
# 4. 검색 결과 포맷팅
# ──────────────────────────────────────────────

def _format_docs(docs: List[Any]) -> str:
    if not docs:
        return "해당 내용을 자료에서 찾을 수 없습니다."

    result_text = []

    for doc in docs:
        metadata = doc.metadata or {}

        source = metadata.get("source", "Unknown")
        file_name = metadata.get("file_name") or os.path.basename(source)
        page = metadata.get("page", "?")
        subject = metadata.get("subject", "Unknown")
        file_type = metadata.get("file_type", "unknown")
        doc_category = metadata.get("doc_category", "unknown")
        relative_path = metadata.get("relative_path", "")

        result_text.append(
            f"--- 문서 시작 ---\n"
            f"{doc.page_content}\n"
            f"--- 문서 끝 ---\n"
            f"[출처: {file_name} / p.{page} / 과목: {subject} / "
            f"유형: {file_type} / 카테고리: {doc_category} / 경로: {relative_path}]"
        )

    return "\n\n".join(result_text)


# ──────────────────────────────────────────────
# 5. 안전 검색 함수
# ──────────────────────────────────────────────

def _safe_similarity_search(
    query: str,
    k: int = 10,
    metadata_filter: Optional[Dict[str, Any]] = None,
):
    try:
        if metadata_filter:
            return vector_db.similarity_search(
                query=query,
                k=k,
                filter=metadata_filter,
            )

        return vector_db.similarity_search(
            query=query,
            k=k,
        )

    except Exception as e:
        print(f"⚠️ metadata filter 검색 실패, 일반 검색으로 전환합니다: {e}")

        return vector_db.similarity_search(
            query=query,
            k=k,
        )


# ──────────────────────────────────────────────
# 6. 내부용 과목 검색 함수
# ──────────────────────────────────────────────

def search_by_subject(query: str, subject: str, k: int = 10) -> str:
    """
    특정 과목 폴더 안에서만 검색합니다.
    """
    docs = _safe_similarity_search(
        query=query,
        k=k,
        metadata_filter={"subject": subject},
    )

    return _format_docs(docs)


# ──────────────────────────────────────────────
# 7. LangChain Tool 함수들
# ──────────────────────────────────────────────

@tool
def search_course_material(query: str) -> str:
    """
    인공지능학과 전체 수업자료에서 개념, 강의 내용, 실습 자료, 과목 내용을 검색합니다.
    """
    subject = extract_subject_from_query(query)

    if subject:
        cleaned_query = query.replace(subject, "").strip()

        if not cleaned_query:
            cleaned_query = query

        return search_by_subject(
            query=cleaned_query,
            subject=subject,
            k=10,
        )

    docs = _safe_similarity_search(
        query=query,
        k=10,
        metadata_filter={"doc_category": "course_material"},
    )

    return _format_docs(docs)


@tool
def search_subject_material(query: str, subject: str) -> str:
    """
    특정 교과목 폴더 안에서만 수업자료를 검색합니다.
    """
    if subject not in SUBJECT_NAMES:
        available_subjects = ", ".join(SUBJECT_NAMES)

        return (
            f"'{subject}' 과목 폴더를 찾을 수 없습니다.\n\n"
            f"현재 사용 가능한 과목명은 다음과 같습니다:\n"
            f"{available_subjects}"
        )

    return search_by_subject(
        query=query,
        subject=subject,
        k=10,
    )


@tool
def search_school_policy(query: str) -> str:
    """
    학교 규정, 교육과정, 졸업요건, 학사 편람, 이수 기준 등 행정성 자료를 검색합니다.
    """
    docs = _safe_similarity_search(
        query=query,
        k=10,
        metadata_filter={"doc_category": "school_policy"},
    )

    return _format_docs(docs)


@tool
def search_course_info(query: str) -> str:
    """
    전체 자료에서 검색합니다.
    수업자료인지 학교 규정인지 애매한 질문일 때 사용합니다.
    """
    subject = extract_subject_from_query(query)

    if subject:
        cleaned_query = query.replace(subject, "").strip()

        if not cleaned_query:
            cleaned_query = query

        return search_by_subject(
            query=cleaned_query,
            subject=subject,
            k=10,
        )

    docs = retriever.invoke(query)

    return _format_docs(docs)


@tool
def list_available_subjects() -> str:
    """
    현재 data 폴더에서 검색 가능한 교과목 목록을 반환합니다.
    """
    if not SUBJECT_NAMES:
        return "현재 data 폴더에서 교과목 폴더를 찾을 수 없습니다."

    subject_text = "\n".join([f"- {subject}" for subject in SUBJECT_NAMES])

    return f"""현재 검색 가능한 교과목은 다음과 같습니다.

{subject_text}"""


# ──────────────────────────────────────────────
# 8. 단독 테스트용
# ──────────────────────────────────────────────
# 아래 코드는 python tools/search_tools.py로 직접 실행할 때만 실행됩니다.
# ai_orchestrator.py에서 import될 때는 실행되지 않습니다.

if __name__ == "__main__":
    print("📁 PROJECT_ROOT:", PROJECT_ROOT)
    print("📁 DATA_DIRECTORY:", DATA_DIRECTORY)
    print("📁 PERSIST_DIRECTORY:", PERSIST_DIRECTORY)

    print("\n📚 감지된 과목 목록:")
    for subject in SUBJECT_NAMES:
        print(f"- {subject}")

    print("\n--- 🔍 띄어쓰기 과목명 감지 테스트 ---")
    test_query = "강화 학습 시험 대비 요약해줘"
    subject = extract_subject_from_query(test_query)
    print("질문:", test_query)
    print("감지된 과목:", subject)

    print("\n--- 🔍 과목명 자동 감지 검색 테스트 ---")
    test_query = "인공지능 시스템 평가 기준이나 수업 내용"
    print(f"질문: {test_query}")
    print(search_course_info.invoke({"query": test_query}))