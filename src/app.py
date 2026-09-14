"""
Streamlit UI - AI Tutor Web App

역할:
1. 학번 입력 기반 로그인
2. AIOrchestrator.process() 호출
3. 질문/응답 채팅 UI 제공
4. 파일 업로드 기반 코드/문서 분석 지원
5. PDF/DOCX/HWP/HWPX/PPTX 등 문서 파서 지원
6. 긴 사용자 입력은 접기 렌더링, AI 답변은 전체 표시
7. ChatGPT/Gemini 스타일 최근 대화 세션 관리
8. 학습 통계 및 취약 주제 확인

실행:
cd ~/AI\ Agent
source aicoprof_env/bin/activate
python -m streamlit run src/app.py --server.port 8501 --server.fileWatcherType none
"""

import os
import sys
import re
import json
import uuid
import zipfile
import zlib
import html
from io import BytesIO
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import streamlit as st


# ──────────────────────────────────────────────
# 0. 경로 설정
# ──────────────────────────────────────────────

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)


# ──────────────────────────────────────────────
# 1. 프로젝트 모듈 import
# ──────────────────────────────────────────────

try:
    from orchestrator.ai_orchestrator import AIOrchestrator
    from utils.user_manager import UserManager
    from config import USER_DB_PATH
    from langchain_core.messages import HumanMessage, AIMessage
except Exception as e:
    st.error("프로젝트 모듈을 불러오는 중 오류가 발생했습니다.")
    st.exception(e)
    st.stop()


# ──────────────────────────────────────────────
# 2. 기본 설정
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="AI Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_UPLOAD_FILES = 5
MAX_SINGLE_FILE_CHARS = 80_000
MAX_TOTAL_UPLOAD_CHARS = 180_000

SUPPORTED_FILE_TYPES = [
    "py", "txt", "md", "json", "csv", "html", "css", "js", "java", "c", "cpp", "ipynb",
    "pdf", "docx", "pptx", "hwp", "hwpx", "xlsx",
]

# 최근 대화 목록은 Streamlit session_state에만 두면 로그아웃/재로그인 시 사라집니다.
# 학번별 JSON 파일로 별도 저장해서 로그인 후에도 최근 대화를 복원합니다.
CHAT_SESSIONS_DIR = os.path.join(CURRENT_DIR, "data", "chat_sessions")
MAX_SAVED_CHAT_SESSIONS = 30
MAX_SAVED_RAW_CONTENT_CHARS = 30_000


# ──────────────────────────────────────────────
# 3. CSS 스타일
# ──────────────────────────────────────────────

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #666;
        font-size: 0.98rem;
        margin-bottom: 1.2rem;
    }

    .sidebar-box {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 12px;
        background-color: #fafafa;
        margin-bottom: 12px;
    }

    .weak-card {
        border: 1px solid #f1caca;
        background: #fff7f7;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }

    .ok-card {
        border: 1px solid #b7e4c7;
        background: #f3fff6;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }

    .small-text {
        color: #666;
        font-size: 0.9rem;
    }

    .file-card {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 12px 14px;
        background: #f8fafc;
        margin: 6px 0 8px 0;
    }

    .file-card-title {
        font-weight: 700;
        margin-bottom: 4px;
    }

    .file-card-meta {
        color: #666;
        font-size: 0.86rem;
    }

    div[data-testid="stFileUploader"] section {
        padding: 0.55rem 0.75rem;
    }

    div[data-testid="stFileUploader"] small {
        font-size: 0.76rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────
# 4. Session State 초기화
# ──────────────────────────────────────────────

def init_session_state():
    defaults = {
        "logged_in": False,
        "student_id": "",
        "orchestrator": None,
        "chat_messages": [],
        "chat_sessions": [],
        "active_chat_id": None,
        "chat_title": "새 대화",
        "last_error": None,
        "main_view": "chat",  # chat / stats / history
        "file_uploader_version": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ──────────────────────────────────────────────
# 5. 기본 Helper
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_orchestrator(student_id: str) -> AIOrchestrator:
    return AIOrchestrator(student_id=student_id, use_json=False)


def get_user_stats(student_id: str) -> Dict[str, Any]:
    manager = UserManager(db_path=USER_DB_PATH, use_json=False)
    user_data = manager.load_user(student_id)

    return {
        "stats": user_data.get("stats", {}),
        "weak_topics": user_data.get("weak_topics", []),
        "quiz_results": user_data.get("quiz_results", []),
        "chat_history": user_data.get("chat_history", []),
    }


def get_welcome_message(student_id: str) -> Dict[str, str]:
    return {
        "role": "assistant",
        "content": (
            f"안녕하세요. 학번 **{student_id}** 기준으로 학습 기록을 불러왔습니다.\n\n"
            "수업 개념 설명, 퀴즈 생성, 채점, 학습 전략 추천을 도와드릴게요."
        ),
    }


def has_user_message(messages: List[Dict[str, Any]]) -> bool:
    return any(msg.get("role") == "user" for msg in messages)


def make_chat_title(messages: List[Dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") != "user":
            continue

        title_source = msg.get("title_content") or msg.get("question") or msg.get("content", "")
        title_source = str(title_source).replace("\n", " ").strip()

        if title_source:
            return title_source[:30] + ("..." if len(title_source) > 30 else "")

    return "새 대화"


def get_chat_sessions_file_path(student_id: str) -> str:
    safe_student_id = re.sub(r"[^0-9A-Za-z가-힣_-]", "_", str(student_id).strip())
    if not safe_student_id:
        safe_student_id = "unknown"
    return os.path.join(CHAT_SESSIONS_DIR, f"{safe_student_id}_chat_sessions.json")


def _make_json_safe(value: Any) -> Any:
    """
    최근 대화 세션을 JSON 파일로 저장하기 위해 기본 타입으로 변환합니다.
    업로드 파일의 원문 텍스트나 과도하게 긴 raw_content는 파일이 너무 커지지 않도록 제한합니다.
    """
    if isinstance(value, dict):
        safe_dict = {}
        for key, item in value.items():
            if key == "text":
                # 업로드 파일 원문은 화면 표시에는 필요 없고, 너무 클 수 있으므로 저장하지 않음
                safe_dict[key] = ""
            elif key == "raw_content" and isinstance(item, str) and len(item) > MAX_SAVED_RAW_CONTENT_CHARS:
                safe_dict[key] = item[:MAX_SAVED_RAW_CONTENT_CHARS] + "\n\n... 저장 길이 제한으로 일부 생략됨 ..."
            else:
                safe_dict[key] = _make_json_safe(item)
        return safe_dict

    if isinstance(value, list):
        return [_make_json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [_make_json_safe(item) for item in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def load_chat_sessions_from_disk(student_id: str) -> List[Dict[str, Any]]:
    path = get_chat_sessions_file_path(student_id)

    if not os.path.exists(path):
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data[:MAX_SAVED_CHAT_SESSIONS]

        if isinstance(data, dict) and isinstance(data.get("sessions"), list):
            return data["sessions"][:MAX_SAVED_CHAT_SESSIONS]

    except Exception:
        return []

    return []


def save_chat_sessions_to_disk(student_id: str, sessions: List[Dict[str, Any]]):
    if not student_id:
        return

    try:
        os.makedirs(CHAT_SESSIONS_DIR, exist_ok=True)
        path = get_chat_sessions_file_path(student_id)
        safe_sessions = _make_json_safe(sessions[:MAX_SAVED_CHAT_SESSIONS])

        with open(path, "w", encoding="utf-8") as f:
            json.dump(safe_sessions, f, ensure_ascii=False, indent=2)

    except Exception:
        # 최근 대화 저장 실패가 채팅 자체를 막으면 안 되므로 조용히 무시합니다.
        pass


def get_orchestrator_runtime_state() -> Dict[str, Any]:
    orch = st.session_state.get("orchestrator")

    if orch is None:
        return {}

    return {
        "current_quiz": getattr(orch, "current_quiz", None),
        "last_quiz_topic": getattr(orch, "last_quiz_topic", None),
        "last_grading_result": getattr(orch, "last_grading_result", None),
        "last_learning_topic": getattr(orch, "last_learning_topic", None),
        "pending_clarification": getattr(orch, "pending_clarification", None),
    }


def restore_orchestrator_runtime_state(runtime_state: Optional[Dict[str, Any]]):
    orch = st.session_state.get("orchestrator")

    if orch is None:
        return

    runtime_state = runtime_state or {}
    orch.current_quiz = runtime_state.get("current_quiz")
    orch.last_quiz_topic = runtime_state.get("last_quiz_topic")
    orch.last_grading_result = runtime_state.get("last_grading_result")
    orch.last_learning_topic = runtime_state.get("last_learning_topic")
    orch.pending_clarification = runtime_state.get("pending_clarification")


def restore_orchestrator_chat_history(messages: List[Dict[str, Any]]):
    orch = st.session_state.get("orchestrator")

    if orch is None:
        return

    orch.chat_history = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("raw_content") or msg.get("content", "")

        if not content:
            continue

        if role == "user":
            orch.chat_history.append(HumanMessage(content=content))
        elif role == "assistant":
            orch.chat_history.append(AIMessage(content=content))


def reset_orchestrator_conversation_state():
    orch = st.session_state.get("orchestrator")

    if orch is None:
        return

    orch.chat_history = []
    orch.current_quiz = None
    orch.last_quiz_topic = None
    orch.last_grading_result = None
    orch.pending_clarification = None


def save_current_chat():
    messages = st.session_state.get("chat_messages", [])

    if not messages or not has_user_message(messages):
        return

    chat_id = st.session_state.get("active_chat_id")

    if chat_id is None:
        chat_id = str(uuid.uuid4())
        st.session_state.active_chat_id = chat_id

    title = make_chat_title(messages)
    st.session_state.chat_title = title

    session_data = {
        "id": chat_id,
        "title": title,
        "messages": [dict(msg) for msg in messages],
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "orchestrator_state": get_orchestrator_runtime_state(),
    }

    sessions = st.session_state.get("chat_sessions", [])
    updated_sessions = [s for s in sessions if s.get("id") != chat_id]
    updated_sessions.insert(0, session_data)
    st.session_state.chat_sessions = updated_sessions[:MAX_SAVED_CHAT_SESSIONS]

    if st.session_state.get("student_id"):
        save_chat_sessions_to_disk(
            st.session_state.student_id,
            st.session_state.chat_sessions,
        )


def start_new_chat():
    save_current_chat()

    st.session_state.active_chat_id = None
    st.session_state.chat_title = "새 대화"
    st.session_state.chat_messages = [get_welcome_message(st.session_state.student_id)]
    st.session_state.main_view = "chat"
    st.session_state.file_uploader_version += 1

    reset_orchestrator_conversation_state()


def open_chat_session(session_id: str):
    save_current_chat()

    for session in st.session_state.chat_sessions:
        if session.get("id") != session_id:
            continue

        st.session_state.active_chat_id = session.get("id")
        st.session_state.chat_title = session.get("title", "새 대화")
        st.session_state.chat_messages = [dict(msg) for msg in session.get("messages", [])]
        st.session_state.main_view = "chat"

        restore_orchestrator_chat_history(st.session_state.chat_messages)
        restore_orchestrator_runtime_state(session.get("orchestrator_state"))
        return


def delete_chat_session(session_id: str):
    """최근 대화 목록에서 특정 대화를 삭제하고 학번별 JSON 파일에도 반영합니다."""
    sessions = st.session_state.get("chat_sessions", [])
    st.session_state.chat_sessions = [
        session for session in sessions
        if session.get("id") != session_id
    ]

    if st.session_state.get("student_id"):
        save_chat_sessions_to_disk(
            st.session_state.student_id,
            st.session_state.chat_sessions,
        )

    # 현재 열어둔 대화를 삭제한 경우, 새 대화 화면으로 전환합니다.
    if st.session_state.get("active_chat_id") == session_id:
        st.session_state.active_chat_id = None
        st.session_state.chat_title = "새 대화"
        st.session_state.chat_messages = [get_welcome_message(st.session_state.student_id)]
        st.session_state.main_view = "chat"
        reset_orchestrator_conversation_state()


def clear_all_chat_sessions():
    """현재 학번의 최근 대화 목록을 모두 삭제합니다."""
    st.session_state.chat_sessions = []
    st.session_state.active_chat_id = None
    st.session_state.chat_title = "새 대화"
    st.session_state.chat_messages = [get_welcome_message(st.session_state.student_id)]
    st.session_state.main_view = "chat"
    reset_orchestrator_conversation_state()

    if st.session_state.get("student_id"):
        save_chat_sessions_to_disk(st.session_state.student_id, [])


def logout():
    # 로그아웃 전 현재 대화와 최근 대화 목록을 학번별 JSON 파일로 저장합니다.
    try:
        save_current_chat()
        if st.session_state.get("student_id"):
            save_chat_sessions_to_disk(
                st.session_state.student_id,
                st.session_state.get("chat_sessions", []),
            )
    except Exception:
        pass

    st.session_state.clear()
    init_session_state()


# ──────────────────────────────────────────────
# 6. 파일 파서 Helper
# ──────────────────────────────────────────────

def clean_extracted_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def decode_text_bytes(raw: bytes) -> str:
    for enc in ["utf-8", "utf-8-sig", "cp949", "euc-kr", "latin-1"]:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def strip_xml_tags(xml_text: str) -> str:
    xml_text = re.sub(r"<[^>]+>", " ", xml_text)
    xml_text = html.unescape(xml_text)
    xml_text = re.sub(r"\s+", " ", xml_text)
    return xml_text.strip()


def extract_text_from_zip_xml(raw: bytes, prefixes: Tuple[str, ...], suffix: str = ".xml") -> str:
    chunks = []

    with zipfile.ZipFile(BytesIO(raw)) as zf:
        names = sorted(zf.namelist())

        for name in names:
            lower = name.lower()
            if not lower.endswith(suffix):
                continue
            if not any(lower.startswith(prefix.lower()) for prefix in prefixes):
                continue

            try:
                xml_text = zf.read(name).decode("utf-8", errors="ignore")
                text = strip_xml_tags(xml_text)
                if text:
                    chunks.append(f"[{name}]\n{text}")
            except Exception:
                continue

    return clean_extracted_text("\n\n".join(chunks))


def parse_pdf(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=raw, filetype="pdf")
        pages = []
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append(f"[page {idx}]\n{text.strip()}")
        return clean_extracted_text("\n\n".join(pages)), warnings
    except Exception as e:
        warnings.append(f"PyMuPDF 추출 실패: {str(e)}")

    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[page {idx}]\n{text.strip()}")
        return clean_extracted_text("\n\n".join(pages)), warnings
    except Exception as e:
        warnings.append(f"pypdf 추출 실패: {str(e)}")

    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[page {idx}]\n{text.strip()}")
        return clean_extracted_text("\n\n".join(pages)), warnings
    except Exception as e:
        warnings.append(f"PyPDF2 추출 실패: {str(e)}")

    return "", warnings


def parse_docx(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        import docx

        document = docx.Document(BytesIO(raw))
        chunks = []

        for para in document.paragraphs:
            if para.text and para.text.strip():
                chunks.append(para.text.strip())

        for table_idx, table in enumerate(document.tables, start=1):
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                chunks.append(f"[table {table_idx}]\n" + "\n".join(rows))

        return clean_extracted_text("\n\n".join(chunks)), warnings
    except Exception as e:
        warnings.append(f"python-docx 추출 실패: {str(e)}")

    try:
        text = extract_text_from_zip_xml(raw, prefixes=("word/document", "word/header", "word/footer"))
        return text, warnings
    except Exception as e:
        warnings.append(f"DOCX XML fallback 추출 실패: {str(e)}")
        return "", warnings


def parse_pptx(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        from pptx import Presentation

        prs = Presentation(BytesIO(raw))
        slides = []

        for slide_idx, slide in enumerate(prs.slides, start=1):
            texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text and shape.text.strip():
                    texts.append(shape.text.strip())
            if texts:
                slides.append(f"[slide {slide_idx}]\n" + "\n".join(texts))

        return clean_extracted_text("\n\n".join(slides)), warnings
    except Exception as e:
        warnings.append(f"python-pptx 추출 실패: {str(e)}")

    try:
        text = extract_text_from_zip_xml(raw, prefixes=("ppt/slides/slide", "ppt/notesSlides/notesSlide"))
        return text, warnings
    except Exception as e:
        warnings.append(f"PPTX XML fallback 추출 실패: {str(e)}")
        return "", warnings


def parse_hwpx(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        text = extract_text_from_zip_xml(
            raw,
            prefixes=("contents/", "section", "bodytext/", "preview/", "header", "footer"),
        )
        return text, warnings
    except Exception as e:
        warnings.append(f"HWPX XML 추출 실패: {str(e)}")
        return "", warnings


def parse_hwp(raw: bytes) -> Tuple[str, List[str]]:
    """
    .hwp는 이진 포맷이라 환경에 따라 추출률이 다릅니다.
    olefile이 설치되어 있으면 BodyText/Section 스트림을 best-effort로 읽습니다.
    """
    warnings = []

    # 일부 HWPX 파일이 .hwp 확장자로 저장된 경우 처리
    if raw[:2] == b"PK":
        return parse_hwpx(raw)

    try:
        import olefile
    except Exception:
        return "", [
            "HWP 추출에는 olefile 패키지가 필요합니다. 설치: pip install olefile",
            "HWP는 이진 포맷이라 PDF/DOCX/PPTX보다 추출 안정성이 낮습니다.",
        ]

    try:
        ole = olefile.OleFileIO(BytesIO(raw))
    except Exception as e:
        return "", [f"HWP OLE 파일 열기 실패: {str(e)}"]

    try:
        compressed = False
        if ole.exists("FileHeader"):
            header = ole.openstream("FileHeader").read()
            if len(header) > 36:
                compressed = bool(header[36] & 0x01)

        chunks = []
        for path in ole.listdir():
            if len(path) < 2:
                continue
            if path[0] != "BodyText" or not path[1].startswith("Section"):
                continue

            stream_name = "/".join(path)
            data = ole.openstream(path).read()

            if compressed:
                try:
                    data = zlib.decompress(data, -15)
                except Exception as e:
                    warnings.append(f"{stream_name} 압축 해제 실패: {str(e)}")
                    continue

            text = data.decode("utf-16le", errors="ignore")
            text = clean_extracted_text(text)
            if text:
                chunks.append(f"[{stream_name}]\n{text}")

        return clean_extracted_text("\n\n".join(chunks)), warnings
    except Exception as e:
        warnings.append(f"HWP 본문 추출 실패: {str(e)}")
        return "", warnings


def parse_xlsx(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        import openpyxl

        wb = openpyxl.load_workbook(BytesIO(raw), data_only=True, read_only=True)
        chunks = []
        for sheet in wb.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if cell is None else str(cell) for cell in row]
                if any(v.strip() for v in values):
                    rows.append(" | ".join(values))
            if rows:
                chunks.append(f"[sheet: {sheet.title}]\n" + "\n".join(rows[:300]))
        return clean_extracted_text("\n\n".join(chunks)), warnings
    except Exception as e:
        warnings.append(f"XLSX 추출 실패: {str(e)}")
        return "", warnings


def parse_ipynb(raw: bytes) -> Tuple[str, List[str]]:
    warnings = []

    try:
        data = json.loads(decode_text_bytes(raw))
        cells = data.get("cells", [])
        chunks = []
        for idx, cell in enumerate(cells, start=1):
            cell_type = cell.get("cell_type", "cell")
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            if source.strip():
                chunks.append(f"[{idx}. {cell_type}]\n{source.strip()}")
        return clean_extracted_text("\n\n".join(chunks)), warnings
    except Exception as e:
        warnings.append(f"IPYNB 추출 실패: {str(e)}")
        return decode_text_bytes(raw), warnings


def extract_text_from_uploaded_file(uploaded_file) -> Dict[str, Any]:
    raw = uploaded_file.getvalue()
    file_name = uploaded_file.name
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    warnings = []
    parser_used = "text"

    if ext == "pdf":
        text, warnings = parse_pdf(raw)
        parser_used = "pdf"
    elif ext == "docx":
        text, warnings = parse_docx(raw)
        parser_used = "docx"
    elif ext == "pptx":
        text, warnings = parse_pptx(raw)
        parser_used = "pptx"
    elif ext == "hwp":
        text, warnings = parse_hwp(raw)
        parser_used = "hwp"
    elif ext == "hwpx":
        text, warnings = parse_hwpx(raw)
        parser_used = "hwpx"
    elif ext == "xlsx":
        text, warnings = parse_xlsx(raw)
        parser_used = "xlsx"
    elif ext == "ipynb":
        text, warnings = parse_ipynb(raw)
        parser_used = "ipynb"
    else:
        text = decode_text_bytes(raw)
        parser_used = "text"

    text = clean_extracted_text(text)
    original_char_count = len(text)
    truncated = False

    if len(text) > MAX_SINGLE_FILE_CHARS:
        text = text[:MAX_SINGLE_FILE_CHARS]
        truncated = True
        warnings.append(
            f"파일 내용이 길어 앞 {MAX_SINGLE_FILE_CHARS:,}자만 AI Tutor에 전달했습니다."
        )

    return {
        "name": file_name,
        "extension": ext,
        "parser_used": parser_used,
        "text": text,
        "line_count": text.count("\n") + 1 if text else 0,
        "char_count": len(text),
        "original_char_count": original_char_count,
        "truncated": truncated,
        "warnings": warnings,
    }


def build_multi_file_user_inputs(user_question: str, uploaded_files: List[Any]) -> Dict[str, Any]:
    selected_files = uploaded_files[:MAX_UPLOAD_FILES]
    ignored_count = max(0, len(uploaded_files) - MAX_UPLOAD_FILES)

    parsed_files = []
    total_chars = 0
    total_warnings = []
    file_blocks = []

    for idx, uploaded_file in enumerate(selected_files, start=1):
        parsed = extract_text_from_uploaded_file(uploaded_file)
        parsed_files.append(parsed)

        file_text = parsed["text"]
        remaining = MAX_TOTAL_UPLOAD_CHARS - total_chars

        if remaining <= 0:
            parsed["warnings"].append("전체 업로드 텍스트 제한으로 이 파일 내용은 AI Tutor에 전달되지 않았습니다.")
            file_text = ""
        elif len(file_text) > remaining:
            file_text = file_text[:remaining]
            parsed["warnings"].append(
                f"전체 업로드 텍스트 제한으로 이 파일은 앞 {remaining:,}자만 전달했습니다."
            )

        total_chars += len(file_text)

        if parsed["warnings"]:
            for warning in parsed["warnings"]:
                total_warnings.append(f"{parsed['name']}: {warning}")

        file_blocks.append(
            f"""[업로드 파일 {idx}]
파일명: {parsed['name']}
확장자: {parsed['extension']}
파서: {parsed['parser_used']}
추출 문자 수: {parsed['char_count']:,}

[파일 내용]
{file_text}
"""
        )

    if ignored_count:
        total_warnings.append(f"파일은 최대 {MAX_UPLOAD_FILES}개까지만 처리합니다. {ignored_count}개 파일은 제외했습니다.")

    file_names = [item["name"] for item in parsed_files]
    display_message = {
        "role": "user",
        "content": f"📎 파일 {len(parsed_files)}개 업로드\n\n{user_question}",
        "title_content": user_question or (file_names[0] if file_names else "파일 업로드"),
        "files": parsed_files,
        "question": user_question,
        "warnings": total_warnings,
    }

    warnings_text = "\n".join([f"- {w}" for w in total_warnings]) if total_warnings else "없음"

    orchestrator_input = f"""{user_question}

[업로드 파일 개수]
{len(parsed_files)}개

[업로드 파일 목록]
{chr(10).join([f'- {name}' for name in file_names])}

[파일 처리 참고사항]
{warnings_text}

[업로드 파일 내용]
{chr(10).join(file_blocks)}
"""

    return {
        "display_message": display_message,
        "orchestrator_input": orchestrator_input,
    }


# ──────────────────────────────────────────────
# 7. 메시지 렌더링
# ──────────────────────────────────────────────

def is_long_text(text: str, max_chars: int = 1200, max_lines: int = 30) -> bool:
    if not text:
        return False
    return len(text) > max_chars or text.count("\n") > max_lines


def looks_like_code(text: str) -> bool:
    code_keywords = [
        "import ", "from ", "def ", "class ", "return ", "try:", "except ",
        "if __name__", "print(", "self.", "st.", "for ", "while ",
    ]
    return any(keyword in text for keyword in code_keywords)


def render_user_message(message: Dict[str, Any]):
    content = message.get("content", "")

    if message.get("files"):
        files = message.get("files", [])
        question = message.get("question", "")
        warnings = message.get("warnings", [])

        st.markdown(
            f"""
            <div class="file-card">
                <div class="file-card-title">📎 파일 {len(files)}개 업로드</div>
                <div class="file-card-meta">파일 내용은 AI Tutor에 전달되었습니다.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if files:
            file_lines = []
            for item in files:
                file_lines.append(
                    f"- `{item.get('name')}` · {item.get('parser_used')} · {item.get('char_count', 0):,}자"
                )
            st.markdown("\n".join(file_lines))

        if warnings:
            with st.expander("파일 처리 참고사항"):
                for warning in warnings:
                    st.warning(warning)

        if question:
            st.markdown(f"**질문**\n\n{question}")
        return

    if message.get("file_name"):
        st.markdown(
            f"""
            <div class="file-card">
                <div class="file-card-title">📎 {message.get('file_name')}</div>
                <div class="file-card-meta">{message.get('file_summary', '파일 내용이 AI Tutor에 전달되었습니다.')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        question = message.get("question")
        if question:
            st.markdown(f"**질문**\n\n{question}")
        return

    if not is_long_text(content):
        st.markdown(content)
        return

    preview = content[:500].strip()

    if looks_like_code(content):
        st.markdown("📄 긴 코드가 입력되었습니다.")
        st.code(preview + "\n\n... 생략됨 ...", language="python")

        with st.expander("전체 코드 보기"):
            st.code(content, language="python")
    else:
        st.markdown(preview + "\n\n... 생략됨 ...")

        with st.expander("전체 내용 보기"):
            st.markdown(content)


def render_assistant_message(message: Dict[str, Any]):
    # 수빈님 요청: AI 답변은 요약하거나 접지 않고 항상 전체 표시
    content = message.get("content", "")
    st.markdown(content)


# ──────────────────────────────────────────────
# 8. Orchestrator 제출
# ──────────────────────────────────────────────

def submit_to_orchestrator(user_input: str, display_message: Optional[Dict[str, Any]] = None):
    orchestrator = st.session_state.orchestrator

    if orchestrator is None:
        st.error("AI Tutor가 초기화되지 않았습니다. 다시 로그인해 주세요.")
        return

    if display_message is None:
        display_message = {
            "role": "user",
            "content": user_input,
            "raw_content": user_input,
            "title_content": user_input,
        }
    else:
        display_message = dict(display_message)
        display_message["raw_content"] = user_input

    st.session_state.chat_messages.append(display_message)

    try:
        with st.spinner("AI Tutor가 답변을 생성하는 중입니다..."):
            response = orchestrator.process(user_input)

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )
        save_current_chat()

    except Exception as e:
        error_message = f"오류가 발생했습니다: {str(e)}"
        st.session_state.last_error = error_message

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )
        save_current_chat()


# ──────────────────────────────────────────────
# 9. 화면 렌더링
# ──────────────────────────────────────────────

def render_login():
    st.markdown('<div class="main-title">🎓 AI Tutor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">학번을 입력하면 개인별 학습 기록, 퀴즈 결과, 취약 주제를 기반으로 응답합니다.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.2, 1])

    with col2:
        st.markdown("### 로그인")
        student_id = st.text_input("학번", placeholder="예: 202192019", key="login_student_id")

        login_button = st.button("AI Tutor 시작하기", use_container_width=True, type="primary")

        if login_button:
            student_id = student_id.strip()

            if not student_id:
                st.warning("학번을 입력해 주세요.")
                return

            try:
                st.session_state.student_id = student_id
                st.session_state.orchestrator = get_orchestrator(student_id)
                st.session_state.logged_in = True

                # 로그아웃 후 다시 로그인해도 왼쪽 최근 대화 목록이 유지되도록 복원
                st.session_state.chat_sessions = load_chat_sessions_from_disk(student_id)
                st.session_state.active_chat_id = None
                st.session_state.chat_title = "새 대화"
                st.session_state.chat_messages = [get_welcome_message(student_id)]
                st.session_state.main_view = "chat"
                st.rerun()

            except Exception as e:
                st.error("로그인 중 오류가 발생했습니다.")
                st.exception(e)


def render_sidebar():
    student_id = st.session_state.student_id

    def _to_accuracy_rate(weakness_rate: Any) -> float:
        try:
            return max(0.0, min(100.0, 100.0 - float(weakness_rate)))
        except Exception:
            return 0.0

    with st.sidebar:
        st.markdown("## 🎓 AI Tutor")
        st.markdown(
            f"""
            <div class="sidebar-box">
            <b>현재 학번</b><br>
            {student_id}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 상단에도 새 채팅 버튼을 유지합니다.
        if st.button("➕ 새 채팅", use_container_width=True):
            start_new_chat()
            st.rerun()

        st.divider()

        # 1) 학습 현황을 먼저 보여줍니다.
        st.markdown("### 📊 학습 현황")
        try:
            stats_data = get_user_stats(student_id)
            stats = stats_data.get("stats", {})
            weak_topics = stats_data.get("weak_topics", [])

            st.metric("퀴즈 풀이", f"{stats.get('total_quizzes', 0)}문제")
            st.metric("평균 정확도", f"{stats.get('accuracy_rate', 0)}%")

            if weak_topics:
                st.markdown("**취약 주제**")
                for topic in weak_topics[:3]:
                    topic_name = topic.get("topic", "알 수 없음")
                    accuracy_rate = _to_accuracy_rate(topic.get("weakness_rate", 0))
                    st.caption(f"• {topic_name}: {accuracy_rate:.1f}%")
            else:
                st.caption("복습이 필요한 주제가 없습니다.")
        except Exception:
            st.caption("학습 현황을 불러올 수 없습니다.")

        st.divider()

        # 2) 주요 메뉴
        if st.button("💬 AI Tutor", use_container_width=True):
            st.session_state.main_view = "chat"
            st.rerun()

        if st.button("📊 나의 학습 통계", use_container_width=True):
            st.session_state.main_view = "stats"
            st.rerun()

        if st.button("🗂️ 저장된 기록", use_container_width=True):
            st.session_state.main_view = "history"
            st.rerun()

        st.divider()

        # 3) 최근 대화는 하단에 배치하되, 여기에도 새 채팅 버튼을 한 번 더 둡니다.
        # 최근 목록까지 내려온 상태에서도 새 채팅을 바로 시작할 수 있게 하기 위한 UI입니다.
        recent_header_col, recent_new_col = st.columns([0.58, 0.42], gap="small")
        with recent_header_col:
            st.markdown("### 최근")
        with recent_new_col:
            if st.button("＋ 새 채팅", key="new_chat_near_recent", use_container_width=True):
                start_new_chat()
                st.rerun()

        sessions = st.session_state.get("chat_sessions", [])

        if not sessions:
            st.caption("아직 저장된 대화가 없습니다.")
        else:
            for session in sessions[:12]:
                session_id = session.get("id")
                title = session.get("title", "새 대화")
                updated_at = session.get("updated_at", "")
                label = f"💬 {title}"

                col_open, col_delete = st.columns([0.86, 0.14], gap="small")

                with col_open:
                    if st.button(label, key=f"chat_{session_id}", use_container_width=True):
                        open_chat_session(session_id)
                        st.rerun()

                with col_delete:
                    if st.button("×", key=f"delete_chat_{session_id}", help="이 최근 대화 삭제", use_container_width=True):
                        delete_chat_session(session_id)
                        st.rerun()

                if updated_at:
                    st.caption(updated_at)

        st.divider()

        if st.button("🚪 로그아웃", use_container_width=True):
            logout()
            st.rerun()

def render_stats_view():
    student_id = st.session_state.student_id

    try:
        data = get_user_stats(student_id)
    except Exception as e:
        st.error("학습 통계를 불러오는 중 오류가 발생했습니다.")
        st.exception(e)
        return

    stats = data.get("stats", {})
    weak_topics = data.get("weak_topics", [])
    quiz_results = data.get("quiz_results", [])

    st.subheader("📊 나의 학습 통계")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("총 퀴즈 풀이", f"{stats.get('total_quizzes', 0)}문제")
    with col2:
        st.metric("정답 수", f"{stats.get('correct_count', 0)}개")
    with col3:
        st.metric("평균 정확도", f"{stats.get('accuracy_rate', 0)}%")
    with col4:
        st.metric("취약 주제 수", f"{stats.get('weak_topic_count', 0)}개")

    st.divider()
    st.subheader("🧩 취약 주제")
    st.caption("정답률이 낮을수록 복습 우선순위가 높습니다.")

    if weak_topics:
        for item in weak_topics:
            topic = item.get("topic", "알 수 없음")
            weakness_rate = item.get("weakness_rate", 0)
            accuracy_rate = max(0.0, min(100.0, 100.0 - float(weakness_rate)))
            weakness_type = item.get("weakness_type", "학습 부족")
            incorrect_count = item.get("incorrect_count", 0)
            correct_count = item.get("correct_count", 0)
            total_attempts = item.get("total_attempts", 0)
            last_studied_at = str(item.get("last_studied_at", ""))[:10]

            st.markdown(
                f"""
                <div class="weak-card">
                    <b>{topic}</b><br>
                    <span class="small-text">
                    {accuracy_rate:.1f}% · 유형: {weakness_type}<br>
                    정답: {correct_count}개 / 오답: {incorrect_count}개 / 총 시도: {total_attempts}회<br>
                    마지막 학습: {last_studied_at}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div class="ok-card">
                아직 누적된 취약 주제가 없습니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("📝 최근 퀴즈 기록")

    if quiz_results:
        for idx, result in enumerate(quiz_results[:10], start=1):
            topic = result.get("topic", "알 수 없음")
            score = result.get("score", 0)
            total_score = result.get("total_score", 100)
            is_correct = result.get("is_correct", False)
            date = str(result.get("date", ""))[:19]
            icon = "✅" if is_correct else "❌"

            st.markdown(
                f"""
                {idx}. {icon} **{topic}**  
                점수: {score}/{total_score} · 날짜: {date}
                """
            )
    else:
        st.info("아직 저장된 퀴즈 기록이 없습니다.")


def render_history_view():
    student_id = st.session_state.student_id

    try:
        data = get_user_stats(student_id)
    except Exception as e:
        st.error("대화 기록을 불러오는 중 오류가 발생했습니다.")
        st.exception(e)
        return

    chat_history = data.get("chat_history", [])

    st.subheader("🗂️ 저장된 기록")
    st.caption("DB에 저장된 최근 대화 기록입니다. 현재 세션의 이어가기 기능은 왼쪽 '최근' 목록을 사용하세요.")

    if not chat_history:
        st.info("아직 저장된 대화 기록이 없습니다.")
        return

    for msg in chat_history[-30:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        timestamp = str(msg.get("timestamp", ""))[:19]

        with st.chat_message(role):
            st.caption(timestamp)
            if role == "user":
                render_user_message({"role": "user", "content": content})
            else:
                render_assistant_message({"role": "assistant", "content": content})


def render_chat_view():
    st.subheader("🤖 AI Tutor 채팅")
    st.caption("수업자료 검색, 개념 설명, 퀴즈 생성, 채점, 학습 전략 추천을 할 수 있습니다.")

    for msg in st.session_state.chat_messages:
        role = msg.get("role", "assistant")

        with st.chat_message(role):
            if role == "user":
                render_user_message(msg)
            else:
                render_assistant_message(msg)

    uploader_key = f"chat_file_upload_{st.session_state.file_uploader_version}"
    uploaded_files = st.file_uploader(
        "파일 첨부",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        key=uploader_key,
        label_visibility="collapsed",
        help=(
            "코드/텍스트/PDF/DOCX/HWP/HWPX/PPTX 파일을 업로드한 뒤 "
            "아래 입력창에 질문을 입력하세요."
        ),
    )

    if uploaded_files:
        if len(uploaded_files) > MAX_UPLOAD_FILES:
            st.warning(f"파일은 최대 {MAX_UPLOAD_FILES}개까지만 처리합니다. 앞 {MAX_UPLOAD_FILES}개만 사용됩니다.")

        shown_files = uploaded_files[:MAX_UPLOAD_FILES]
        st.caption(
            "📎 첨부됨: "
            + ", ".join([file.name for file in shown_files])
            + " — 아래 입력창에 이 파일에 대한 질문을 입력하세요."
        )

    user_input = st.chat_input("질문을 입력하세요. 예: 강화학습 관련 퀴즈 여러개 만들어줘")

    if user_input:
        if uploaded_files:
            built = build_multi_file_user_inputs(user_input, uploaded_files)
            submit_to_orchestrator(
                built["orchestrator_input"],
                display_message=built["display_message"],
            )
            st.session_state.file_uploader_version += 1
        else:
            submit_to_orchestrator(user_input)

        st.rerun()


def render_main_app():
    render_sidebar()

    st.markdown('<div class="main-title">🎓 AI Tutor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">수업자료 기반 RAG 검색 · 퀴즈 생성/채점 · 학습자 모델 기반 복습 추천</div>',
        unsafe_allow_html=True,
    )

    current_view = st.session_state.get("main_view", "chat")

    if current_view == "stats":
        render_stats_view()
    elif current_view == "history":
        render_history_view()
    else:
        render_chat_view()


# ──────────────────────────────────────────────
# 10. Entry Point
# ──────────────────────────────────────────────

if not st.session_state.logged_in:
    render_login()
else:
    render_main_app()
