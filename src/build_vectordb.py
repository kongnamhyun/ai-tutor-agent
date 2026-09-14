import os
import shutil
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPowerPointLoader,
    NotebookLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# 현재 파일 위치: /home/a202192019/AI Agent/src/build_vectordb.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 프로젝트 루트: /home/a202192019/AI Agent
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Chroma DB 저장 위치: /home/a202192019/AI Agent/chroma_db
PERSIST_DIRECTORY = os.path.join(PROJECT_ROOT, "chroma_db")

# 자료 폴더 위치: /home/a202192019/AI Agent/data
DATA_DIRECTORY = os.path.join(PROJECT_ROOT, "data")

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".ipynb"}

POLICY_KEYWORDS = [
    "규정",
    "학칙",
    "교육과정",
    "편람",
    "졸업",
    "수료",
    "학사",
    "장학",
    "성적",
    "이수",
]


def _extract_subject(file_path: str) -> str:
    rel_path = os.path.relpath(file_path, DATA_DIRECTORY)
    parts = rel_path.split(os.path.sep)
    return parts[0] if parts else "Unknown"


def _extract_file_type(ext: str) -> str:
    if ext == ".pdf":
        return "pdf"
    if ext == ".pptx":
        return "pptx"
    if ext == ".ipynb":
        return "ipynb"
    return "unknown"


def _classify_doc_category(file_path: str, subject: str) -> str:
    text = f"{file_path} {subject}".lower()

    if any(keyword.lower() in text for keyword in POLICY_KEYWORDS):
        return "school_policy"

    return "course_material"


def _load_documents_by_extension(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return PyPDFLoader(file_path).load()

    if ext == ".pptx":
        return UnstructuredPowerPointLoader(file_path).load()

    if ext == ".ipynb":
        return NotebookLoader(
            file_path,
            include_outputs=True,
            max_output_length=2000,
        ).load()

    raise ValueError(f"지원하지 않는 파일 확장자입니다: {ext}")


def build_vector_db():
    print("🚀 Vector DB 구축을 시작합니다...")
    print(f"📁 DATA_DIRECTORY: {DATA_DIRECTORY}")
    print(f"📁 PERSIST_DIRECTORY: {PERSIST_DIRECTORY}")

    if not os.path.exists(DATA_DIRECTORY):
        print(f"❌ data 폴더를 찾을 수 없습니다: {DATA_DIRECTORY}")
        return None

    if os.path.exists(PERSIST_DIRECTORY):
        print(f"🧹 기존 Chroma DB '{PERSIST_DIRECTORY}'을(를) 초기화합니다.")
        shutil.rmtree(PERSIST_DIRECTORY)

    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

    documents = []

    for root, _, files in os.walk(DATA_DIRECTORY):
        for filename in files:
            file_path = os.path.join(root, filename)
            ext = os.path.splitext(file_path)[1].lower()

            if ext not in SUPPORTED_EXTENSIONS:
                continue

            subject = _extract_subject(file_path)
            file_name = os.path.basename(file_path)
            relative_path = os.path.relpath(file_path, DATA_DIRECTORY)
            file_type = _extract_file_type(ext)
            doc_category = _classify_doc_category(file_path, subject)

            print(
                f"📄 로드 중: {file_path} "
                f"(subject={subject}, category={doc_category}, type={file_type})"
            )

            try:
                loaded_docs = _load_documents_by_extension(file_path)

                for doc in loaded_docs:
                    if doc.metadata is None:
                        doc.metadata = {}

                    doc.metadata["subject"] = subject
                    doc.metadata["file_name"] = file_name
                    doc.metadata["file_type"] = file_type
                    doc.metadata["relative_path"] = relative_path
                    doc.metadata["doc_category"] = doc_category

                documents.extend(loaded_docs)

            except Exception as e:
                print(f"⚠️ 로드 실패: {file_path} → {e}")

    if not documents:
        print("❌ 처리할 수 있는 문서가 없습니다.")
        print(f"현재 탐색한 data 경로: {DATA_DIRECTORY}")
        print("지원 확장자: .pdf, .pptx, .ipynb")
        return None

    print(f"✅ 총 {len(documents)}개 문서를 로드했습니다.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"✂️ 문서를 {len(chunks)}개의 텍스트 조각으로 분할했습니다.")

    print("🧠 텍스트 임베딩 중...")
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    print(f"🎉 Vector DB 구축 완료! '{PERSIST_DIRECTORY}' 폴더에 저장되었습니다.")
    return vector_db


def test_retrieval(vector_db):
    print("\n--- 🔍 RAG 검색 테스트 ---")

    query = "인공지능 시스템 과목의 평가 기준이나 수업 내용"
    print(f"질문: {query}")

    results = vector_db.similarity_search(query, k=3)

    for i, doc in enumerate(results):
        print(f"\n[검색된 문서 {i + 1}]")
        print(f"- 출처: {doc.metadata.get('source')}")
        print(f"- 파일명: {doc.metadata.get('file_name')}")
        print(f"- 과목: {doc.metadata.get('subject')}")
        print(f"- 유형: {doc.metadata.get('file_type')}")
        print(f"- 카테고리: {doc.metadata.get('doc_category')}")
        print(f"- 페이지: {doc.metadata.get('page')}")
        print(f"- 내용: {doc.page_content[:200]}...")


if __name__ == "__main__":
    db = build_vector_db()
    if db:
        test_retrieval(db)