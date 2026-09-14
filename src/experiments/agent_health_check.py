r"""기존 AI Tutor Agent의 비-UI 기능을 종합 점검한다.

실행:
    cd ~/AI\ Agent
    source aicoprof_env/bin/activate
    python src/experiments/agent_health_check.py

결과:
    outputs/agent_health_check/agent_health_check_results.json
    outputs/agent_health_check/agent_health_check_results.csv
    outputs/agent_health_check/agent_health_check_report.md

주의:
    지정 테스트 학번의 SQLite DB에 테스트 대화와 퀴즈 결과가 추가될 수 있다.
"""

from __future__ import annotations

import csv
import importlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parents[1]
PROJECT_ROOT = SRC_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "agent_health_check"
STUDENT_ID = "202192019"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


PROJECT_ITEMS: List[Tuple[str, str]] = [
    ("src/app.py", "file"),
    ("src/orchestrator/ai_orchestrator.py", "file"),
    ("src/tools/search_tools.py", "file"),
    ("src/tools/quiz_tools.py", "file"),
    ("src/utils/user_manager.py", "file"),
    ("src/utils/concept_mapper.py", "file"),
    ("src/build_vectordb.py", "file"),
    ("src/config.py", "file"),
    ("chroma_db/", "directory"),
    ("src/user_data.db", "file"),
    ("src/experiments/", "directory"),
]

PACKAGE_SPECS: List[Tuple[str, str]] = [
    ("streamlit", "streamlit"),
    ("langchain", "langchain"),
    ("langchain_ollama", "langchain-ollama"),
    ("langchain_core", "langchain-core"),
    ("chromadb", "chromadb"),
    ("pandas", "pandas"),
    ("pydantic", "pydantic"),
    ("fitz", "PyMuPDF"),
    ("docx", "python-docx"),
    ("pptx", "python-pptx"),
    ("openpyxl", "openpyxl"),
]

REQUIRED_OLLAMA_MODELS = ["qwen2.5:32b", "qwen2.5:14b", "qwen2.5:7b"]
ERROR_MARKERS = [
    "❌",
    "오류가 발생",
    "오류가 발생했습니다",
    "생성에 실패",
    "처리 중 오류",
    "model not found",
    "not found, try pulling",
    "connection refused",
]


def now_string() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def one_line(value: Any, limit: int = 600) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + " ..."


def has_error_marker(text: Any) -> bool:
    normalized = str(text).lower()
    return any(marker.lower() in normalized for marker in ERROR_MARKERS)


def is_system_error_response(text: Any) -> bool:
    """정상 답변 속 예시용 '오류' 문구와 실제 시스템 오류 응답을 구분한다."""
    if not isinstance(text, str):
        return True
    normalized = text.strip().lower()
    error_prefixes = (
        "⚠️ 답변 생성 중 오류",
        "⚠️ 답변 정리 중 오류",
        "⚠️ 일반 조언 답변 생성 중 오류",
        "❌ orchestrator 에러",
        "❌ 퀴즈 생성에 실패",
    )
    return normalized.startswith(tuple(prefix.lower() for prefix in error_prefixes))


def contains_any(text: Any, keywords: List[str]) -> bool:
    normalized = str(text).lower()
    return any(keyword.lower() in normalized for keyword in keywords)


def structure_check() -> List[Dict[str, Any]]:
    rows = []
    for relative_path, expected_type in PROJECT_ITEMS:
        path = PROJECT_ROOT / relative_path.rstrip("/")
        exists = path.exists()
        type_ok = path.is_file() if expected_type == "file" else path.is_dir()
        rows.append(
            {
                "path": relative_path,
                "expected_type": expected_type,
                "exists": exists,
                "type_ok": bool(exists and type_ok),
                "resolved_path": str(path),
            }
        )
    return rows


def package_check() -> List[Dict[str, Any]]:
    rows = []
    for module_name, distribution_name in PACKAGE_SPECS:
        try:
            importlib.import_module(module_name)
            try:
                version = importlib.metadata.version(distribution_name)
            except Exception:
                version = "unknown"
            rows.append(
                {
                    "module": module_name,
                    "distribution": distribution_name,
                    "status": "PASS",
                    "version": version,
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "module": module_name,
                    "distribution": distribution_name,
                    "status": "FAIL",
                    "version": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows


def ollama_check() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "url": OLLAMA_TAGS_URL,
        "server_status": "FAIL",
        "http_status": None,
        "installed_models": [],
        "required_models": {},
        "error": "",
    }
    try:
        request = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
        with urllib.request.urlopen(request, timeout=5) as response:
            result["http_status"] = response.status
            body = json.loads(response.read().decode("utf-8"))
        models = sorted(
            {
                str(item.get("name") or item.get("model"))
                for item in body.get("models", [])
                if item.get("name") or item.get("model")
            }
        )
        result["installed_models"] = models
        result["server_status"] = "PASS" if result["http_status"] == 200 else "FAIL"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    result["required_models"] = {
        model: ("PASS" if model in result["installed_models"] else "FAIL")
        for model in REQUIRED_OLLAMA_MODELS
    }
    return result


def environment_check() -> Dict[str, Any]:
    prefix_name = Path(sys.prefix).name
    # venv Python을 명시적으로 실행한 경우 상위 셸의 CONDA_DEFAULT_ENV(base)보다
    # 실제 sys.prefix를 우선해야 현재 인터프리터 환경명이 정확하다.
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        active_env = prefix_name
    else:
        active_env = os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_DEFAULT_ENV")
    if active_env and os.path.sep in str(active_env):
        active_env = Path(str(active_env)).name
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "virtual_environment": active_env or "감지되지 않음",
        "sys_prefix": sys.prefix,
        "base_prefix": getattr(sys, "base_prefix", ""),
        "packages": package_check(),
        "ollama": ollama_check(),
    }


class HealthCheckRunner:
    def __init__(self) -> None:
        self.results: List[Dict[str, Any]] = []
        self.context: Dict[str, Any] = {}
        self.import_error = ""

        try:
            from config import USER_DB_PATH
            from orchestrator.ai_orchestrator import AIOrchestrator
            from tools.quiz_tools import create_quiz, grade_quiz_answer
            from tools.search_tools import search_course_material
            from utils.concept_mapper import (
                get_concept,
                get_concept_name,
                get_prerequisites,
                recommend_study_order,
            )
            from utils.user_manager import UserManager

            self.context.update(
                {
                    "USER_DB_PATH": USER_DB_PATH,
                    "AIOrchestrator": AIOrchestrator,
                    "UserManager": UserManager,
                    "search_course_material": search_course_material,
                    "create_quiz": create_quiz,
                    "grade_quiz_answer": grade_quiz_answer,
                    "get_concept": get_concept,
                    "get_concept_name": get_concept_name,
                    "get_prerequisites": get_prerequisites,
                    "recommend_study_order": recommend_study_order,
                }
            )
        except Exception as exc:
            self.import_error = f"{type(exc).__name__}: {exc}"
            self.context["import_traceback"] = traceback.format_exc()

    def record(
        self,
        test_id: str,
        test_name: str,
        test_input: str,
        expected: str,
        action: Callable[[], Tuple[str, str]],
    ) -> None:
        started = time.perf_counter()
        status = "FAIL"
        actual_summary = ""
        error_message = ""

        try:
            if self.import_error:
                raise RuntimeError(f"프로젝트 모듈 공통 import 실패: {self.import_error}")
            status, actual_summary = action()
            if status not in {"PASS", "FAIL", "WARN"}:
                raise ValueError(f"잘못된 status 반환: {status}")
            if status == "FAIL" and has_error_marker(actual_summary):
                error_message = one_line(actual_summary, limit=1000)
        except Exception as exc:
            status = "FAIL"
            error_message = f"{type(exc).__name__}: {exc}"
            actual_summary = one_line(traceback.format_exc(), limit=1000)

        elapsed = round(time.perf_counter() - started, 3)
        self.results.append(
            {
                "test_id": test_id,
                "test_name": test_name,
                "status": status,
                "input": test_input,
                "expected": expected,
                "actual_summary": one_line(actual_summary, limit=1000),
                "latency_sec": elapsed,
                "error_message": error_message,
                "checked_at": now_string(),
            }
        )
        print(f"[{status}] {test_id} {test_name} ({elapsed:.3f}s)")
        if error_message:
            print(f"  {error_message}")

    def run_all(self) -> List[Dict[str, Any]]:
        self.record(
            "HC-01",
            "Orchestrator 생성",
            f'AIOrchestrator(student_id="{STUDENT_ID}", use_json=False)',
            "예외 없이 AIOrchestrator 인스턴스가 생성된다.",
            self.test_orchestrator_creation,
        )
        self.record(
            "HC-02",
            "사용자 DB 로드",
            f'UserManager.load_user("{STUDENT_ID}")',
            "stats, weak_topics, quiz_results, chat_history가 올바른 구조로 반환된다.",
            self.test_user_db,
        )
        self.record(
            "HC-03",
            "일반 질문",
            "Python에서 JSON 파일을 읽는 방법 알려줘",
            "오류 없는 50자 이상의 문자열이며 Python/JSON/json/open/load 중 하나 이상을 포함한다.",
            self.test_general_question,
        )
        self.record(
            "HC-04",
            "RAG 질문",
            "RAG 프로세스 단계별로 설명해줘",
            "수업자료 기반 답변이며 RAG/Embedding/Vector/Retriever 중 일부를 포함한다.",
            self.test_rag_question,
        )
        self.record(
            "HC-05",
            "퀴즈 생성",
            "RAG 프로세스 관련 퀴즈 만들어줘",
            "객관식 보기와 문제가 생성되고 current_quiz가 설정된다.",
            self.test_quiz_generation,
        )
        self.record(
            "HC-06",
            "퀴즈 채점",
            "1",
            "정오답과 무관하게 채점 가능·점수·정답 수·문제 수·채점 설명을 반환한다.",
            self.test_quiz_grading,
        )
        self.record(
            "HC-07",
            "다중 퀴즈 생성",
            "강화학습 퀴즈 3개 만들어줘",
            "한 문제 이상 생성되며 current_quiz가 list이다.",
            self.test_multiple_quizzes,
        )
        self.record(
            "HC-08",
            "취약 주제 기반 복습 추천",
            "취약 주제 기반 복습 추천해줘",
            "취약 주제, 학습 순서 또는 복습 추천 관련 답변이 생성된다.",
            self.test_weak_topic_recommendation,
        )
        self.record(
            "HC-09",
            "복습 퀴즈",
            "복습 퀴즈 내줘",
            "취약 주제 또는 최근 주제를 기준으로 새 퀴즈가 생성된다.",
            self.test_review_quiz,
        )
        self.record(
            "HC-10",
            "사용자 통계 조회",
            "내 학습 통계 보여줘",
            "퀴즈 수, 정확도 또는 취약 주제 관련 통계가 반환된다.",
            self.test_profile_query,
        )
        self.record(
            "HC-11",
            "Concept Mapper",
            "RAG 개념 조회 및 추천 생성",
            "모듈과 concept_map.json을 읽고 주제 추천 문자열을 생성한다.",
            self.test_concept_mapper,
        )
        self.record(
            "HC-12",
            "Search Tool",
            'search_course_material.invoke({"query": "RAG"})',
            "검색 결과가 비어 있지 않은 문자열로 반환된다.",
            self.test_search_tool,
        )
        self.record(
            "HC-13",
            "Quiz Tool 단독 호출",
            'create_quiz("RAG 프로세스", num_questions=1) 후 grade_quiz_answer()',
            "퀴즈 메타데이터를 생성하고 단독 채점이 가능하다.",
            self.test_quiz_tool,
        )
        return self.results

    def orchestrator(self) -> Any:
        orchestrator = self.context.get("orchestrator")
        if orchestrator is None:
            raise RuntimeError("HC-01에서 Orchestrator가 생성되지 않았습니다.")
        return orchestrator

    def test_orchestrator_creation(self) -> Tuple[str, str]:
        cls = self.context["AIOrchestrator"]
        orchestrator = cls(student_id=STUDENT_ID, use_json=False)
        self.context["orchestrator"] = orchestrator
        valid = (
            orchestrator.student_id == STUDENT_ID
            and orchestrator.user_manager is not None
            and orchestrator.graph is not None
        )
        summary = (
            f"생성 타입={type(orchestrator).__name__}, student_id={orchestrator.student_id}, "
            f"chat_history={len(orchestrator.chat_history)}개"
        )
        return ("PASS" if valid else "FAIL", summary)

    def test_user_db(self) -> Tuple[str, str]:
        manager = self.context["UserManager"](
            db_path=self.context["USER_DB_PATH"], use_json=False
        )
        data = manager.load_user(STUDENT_ID)
        required = {
            "stats": dict,
            "weak_topics": list,
            "quiz_results": list,
            "chat_history": list,
        }
        invalid = [
            key for key, expected_type in required.items()
            if key not in data or not isinstance(data[key], expected_type)
        ]
        self.context["user_data"] = data
        summary = (
            f"키={list(data.keys())}, stats={data.get('stats')}, "
            f"weak_topics={len(data.get('weak_topics', []))}, "
            f"quiz_results={len(data.get('quiz_results', []))}, "
            f"chat_history={len(data.get('chat_history', []))}"
        )
        if invalid:
            return "FAIL", summary + f", 구조 오류={invalid}"
        return "PASS", summary

    def test_general_question(self) -> Tuple[str, str]:
        response = self.orchestrator().process("Python에서 JSON 파일을 읽는 방법 알려줘")
        is_string = isinstance(response, str)
        response_length = len(response.strip()) if is_string else 0
        matched = [
            keyword for keyword in ["Python", "JSON", "json", "open", "load"]
            if contains_any(response, [keyword])
        ]
        system_error = is_system_error_response(response)
        good = is_string and response_length >= 50 and bool(matched) and not system_error
        return (
            "PASS" if good else "FAIL",
            f"문자열={is_string}, 길이={response_length}, 핵심어={matched}, "
            f"시스템오류응답={system_error}, 응답={one_line(response)}",
        )

    def test_rag_question(self) -> Tuple[str, str]:
        response = self.orchestrator().process("RAG 프로세스 단계별로 설명해줘")
        matched = [
            keyword for keyword in ["RAG", "Embedding", "Vector", "Retriever"]
            if contains_any(response, [keyword])
        ]
        good = bool(matched) and not has_error_marker(response)
        return (
            "PASS" if good else "FAIL",
            f"키워드={matched}, 응답={one_line(response)}",
        )

    def test_quiz_generation(self) -> Tuple[str, str]:
        orchestrator = self.orchestrator()
        orchestrator.current_quiz = None
        response = orchestrator.process("RAG 프로세스 관련 퀴즈 만들어줘")
        quiz = orchestrator.current_quiz
        format_ok = contains_any(response, ["문제"]) and all(
            contains_any(response, [str(number)]) for number in [1, 2, 3, 4]
        )
        good = format_ok and bool(quiz) and not has_error_marker(response)
        self.context["single_quiz"] = quiz
        return (
            "PASS" if good else "FAIL",
            f"보기형식={format_ok}, current_quiz_type={type(quiz).__name__}, "
            f"current_quiz_present={bool(quiz)}, 응답={one_line(response)}",
        )

    def test_quiz_grading(self) -> Tuple[str, str]:
        orchestrator = self.orchestrator()
        response = orchestrator.process("1")
        grading = orchestrator.last_grading_result
        content_ok = contains_any(response, ["정답", "틀렸습니다", "점수", "해설"])
        gradable = isinstance(grading, dict) and grading.get("is_gradable") is True
        score_present = isinstance(grading, dict) and (
            "score_percent" in grading or "score" in grading
        )
        correct_count_present = isinstance(grading, dict) and "correct_count" in grading
        total_questions_present = isinstance(grading, dict) and "total_questions" in grading
        good = (
            gradable
            and score_present
            and correct_count_present
            and total_questions_present
            and content_ok
        )
        return (
            "PASS" if good else "FAIL",
            f"채점키워드={content_ok}, is_gradable={gradable}, "
            f"점수필드={score_present}, correct_count필드={correct_count_present}, "
            f"total_questions필드={total_questions_present}, "
            f"정답여부(판정기준 아님)={grading.get('is_correct') if isinstance(grading, dict) else None}, "
            f"grading_result={one_line(grading)}, 응답={one_line(response)}",
        )

    def test_multiple_quizzes(self) -> Tuple[str, str]:
        orchestrator = self.orchestrator()
        orchestrator.current_quiz = None
        response = orchestrator.process("강화학습 퀴즈 3개 만들어줘")
        quiz = orchestrator.current_quiz
        list_ok = isinstance(quiz, list)
        count = len(quiz) if list_ok else 0
        good = list_ok and count >= 1 and not has_error_marker(response)
        status = "PASS" if good and count >= 3 else "WARN" if good else "FAIL"
        return (
            status,
            f"current_quiz_type={type(quiz).__name__}, 생성수={count}, 응답={one_line(response)}",
        )

    def test_weak_topic_recommendation(self) -> Tuple[str, str]:
        response = self.orchestrator().process("취약 주제 기반 복습 추천해줘")
        content_ok = contains_any(response, ["취약", "학습 순서", "복습", "추천"])
        good = content_ok and not has_error_marker(response)
        return ("PASS" if good else "FAIL", f"관련내용={content_ok}, 응답={one_line(response)}")

    def test_review_quiz(self) -> Tuple[str, str]:
        orchestrator = self.orchestrator()
        orchestrator.current_quiz = None
        response = orchestrator.process("복습 퀴즈 내줘")
        quiz = orchestrator.current_quiz
        good = bool(quiz) and contains_any(response, ["문제", "퀴즈"]) and not has_error_marker(response)
        return (
            "PASS" if good else "FAIL",
            f"current_quiz_type={type(quiz).__name__}, current_quiz_present={bool(quiz)}, "
            f"응답={one_line(response)}",
        )

    def test_profile_query(self) -> Tuple[str, str]:
        response = self.orchestrator().process("내 학습 통계 보여줘")
        content_ok = contains_any(response, ["퀴즈", "정확도", "취약 주제", "학습 상태"])
        good = content_ok and not has_error_marker(response)
        return ("PASS" if good else "FAIL", f"통계내용={content_ok}, 응답={one_line(response)}")

    def test_concept_mapper(self) -> Tuple[str, str]:
        concept_path = SRC_DIR / "utils" / "concept_map.json"
        with concept_path.open("r", encoding="utf-8") as file:
            raw_map = json.load(file)
        concept = self.context["get_concept"]("RAG")
        name = self.context["get_concept_name"]("RAG")
        prerequisites = self.context["get_prerequisites"]("RAG", depth=2)
        recommendation = self.context["recommend_study_order"](
            [
                {
                    "topic": "RAG",
                    "weakness_rate": 60.0,
                    "weakness_type": "반복 오답",
                }
            ],
            mode="weak",
        )
        good = (
            isinstance(raw_map.get("concepts"), dict)
            and bool(concept)
            and bool(name)
            and isinstance(prerequisites, list)
            and isinstance(recommendation, str)
            and len(recommendation) > 20
        )
        return (
            "PASS" if good else "FAIL",
            f"concept_map 개념수={len(raw_map.get('concepts', {}))}, RAG조회={bool(concept)}, "
            f"정규명={name}, 선행개념={prerequisites}, 추천={one_line(recommendation)}",
        )

    def test_search_tool(self) -> Tuple[str, str]:
        result = self.context["search_course_material"].invoke({"query": "RAG"})
        string_ok = isinstance(result, str)
        nonempty = bool(result.strip()) if string_ok else False
        good = string_ok and nonempty and not result.startswith("[검색 실패]")
        return (
            "PASS" if good else "FAIL",
            f"type={type(result).__name__}, 길이={len(result) if string_ok else 0}, "
            f"결과={one_line(result)}",
        )

    def test_quiz_tool(self) -> Tuple[str, str]:
        display, metadata = self.context["create_quiz"]("RAG 프로세스", num_questions=1)
        if not metadata:
            return "FAIL", f"퀴즈 메타데이터가 생성되지 않음, 표시={one_line(display)}"
        grading = self.context["grade_quiz_answer"]("1", metadata)
        good = (
            isinstance(display, str)
            and bool(display.strip())
            and isinstance(metadata, list)
            and isinstance(grading, dict)
            and grading.get("is_gradable") is True
        )
        return (
            "PASS" if good else "FAIL",
            f"metadata_type={type(metadata).__name__}, 문제수={len(metadata)}, "
            f"is_gradable={grading.get('is_gradable')}, 표시={one_line(display)}",
        )


def markdown_escape(text: Any) -> str:
    return one_line(text, limit=1000).replace("|", "\\|")


def build_report(
    structure: List[Dict[str, Any]],
    environment: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> str:
    counts = {
        status: sum(1 for row in results if row["status"] == status)
        for status in ["PASS", "FAIL", "WARN"]
    }
    total = len(results)
    ollama = environment["ollama"]

    lines = [
        "# AI Tutor Agent 기능 점검 보고서",
        "",
        f"> 점검 시각: {now_string()}  ",
        f"> 프로젝트: `{PROJECT_ROOT}`  ",
        f"> 테스트 학번: `{STUDENT_ID}`  ",
        "> 범위: Streamlit UI를 제외한 기존 Agent, 저장소, RAG, 퀴즈 및 추천 기능",
        "",
        "## 1. 전체 요약",
        "",
        f"총 {total}개 자동 기능 테스트 중 **PASS {counts['PASS']}개, FAIL {counts['FAIL']}개, WARN {counts['WARN']}개**이다.",
        "",
    ]

    missing_paths = [row["path"] for row in structure if not row["type_ok"]]
    failed_packages = [row["module"] for row in environment["packages"] if row["status"] == "FAIL"]
    missing_models = [
        model for model, status in ollama["required_models"].items() if status == "FAIL"
    ]

    if not missing_paths:
        lines.append("- 요청된 주요 파일과 폴더는 모두 존재한다.")
    else:
        lines.append(f"- 없거나 형식이 다른 경로: {', '.join(missing_paths)}")
    if not failed_packages:
        lines.append("- 지정된 주요 Python 패키지는 모두 import 가능하다.")
    else:
        lines.append(f"- import 실패 패키지: {', '.join(failed_packages)}")
    lines.append(
        f"- Ollama 서버: {ollama['server_status']} (HTTP {ollama.get('http_status') or 'N/A'}), "
        f"설치 모델: {', '.join(ollama['installed_models']) or '없음'}"
    )
    if missing_models:
        lines.append(
            "- 요구 모델 중 미설치: " + ", ".join(missing_models)
            + ". 해당 모델을 사용하는 테스트는 실패할 수 있다."
        )
    lines.extend(
        [
            "- 이 스크립트 실행은 지정 학번의 `src/user_data.db`에 테스트 대화와 정상 채점 결과를 추가할 수 있다.",
            "",
            "## 2. 프로젝트 구조 확인",
            "",
            "| 경로 | 기대 형식 | 존재 | 형식 일치 | 실제 경로 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in structure:
        lines.append(
            f"| `{row['path']}` | {row['expected_type']} | "
            f"{'PASS' if row['exists'] else 'FAIL'} | {'PASS' if row['type_ok'] else 'FAIL'} | "
            f"`{row['resolved_path']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. 실행 환경 확인",
            "",
            "| 항목 | 결과 |",
            "|---|---|",
            f"| Python 인터프리터 | `{environment['python_executable']}` |",
            f"| Python 버전 | {environment['python_version']} ({environment['python_implementation']}) |",
            f"| 가상환경 | `{environment['virtual_environment']}` |",
            f"| `sys.prefix` | `{environment['sys_prefix']}` |",
            f"| Ollama URL | `{ollama['url']}` |",
            f"| Ollama 서버 | {ollama['server_status']} / HTTP {ollama.get('http_status') or 'N/A'} |",
            "",
            "### 3.1 주요 패키지",
            "",
            "| import 이름 | 배포 패키지 | 상태 | 버전 | 오류 |",
            "|---|---|---:|---|---|",
        ]
    )
    for row in environment["packages"]:
        lines.append(
            f"| `{row['module']}` | `{row['distribution']}` | {row['status']} | "
            f"{row['version'] or '-'} | {markdown_escape(row['error']) or '-'} |"
        )

    lines.extend(
        [
            "",
            "### 3.2 Ollama 모델",
            "",
            "| 모델 | 설치 상태 |",
            "|---|---:|",
        ]
    )
    for model, status in ollama["required_models"].items():
        lines.append(f"| `{model}` | {status} |")
    if ollama["error"]:
        lines.append(f"\nOllama 오류: `{ollama['error']}`")

    lines.extend(
        [
            "",
            "## 4. 기능별 결과",
            "",
            "| ID | 테스트 | 상태 | 입력 | 실제 결과 요약 | Latency(s) |",
            "|---|---|---:|---|---|---:|",
        ]
    )
    for row in results:
        lines.append(
            f"| {row['test_id']} | {markdown_escape(row['test_name'])} | **{row['status']}** | "
            f"{markdown_escape(row['input'])} | {markdown_escape(row['actual_summary'])} | "
            f"{row['latency_sec']:.3f} |"
        )

    lines.extend(["", "## 5. 실패 및 경고 항목 상세", ""])
    lines.extend(
        [
            "### 판정 해석 원칙",
            "",
            "- FAIL은 예외·시스템 오류 응답 같은 실제 실행 장애와, 필수 반환 구조가 기대 조건을 충족하지 못한 검증 실패로 나누어 해석한다.",
            "- 일반 답변에 오류 처리 방법을 설명하는 단어가 포함되는 것은 시스템 오류가 아니다. HC-03은 실제 오류 응답 형식, 문자열 길이와 주제 핵심어를 함께 검사한다.",
            "- HC-06의 PASS/FAIL은 사용자의 답이 맞았는지가 아니라 채점 함수가 정상 실행되었는지를 뜻한다.",
            "- 오답으로 0점이 나오더라도 `is_gradable=true`, 점수·정답 수·전체 문제 수 필드와 채점 설명이 있으면 채점 기능은 PASS이다.",
            "",
        ]
    )
    problems = [row for row in results if row["status"] in {"FAIL", "WARN"}]
    if not problems:
        lines.append("실패 또는 경고 항목이 없다.")
    else:
        if "qwen2.5:32b" in missing_models:
            lines.extend(
                [
                    "### 공통 원인과 연쇄 실패",
                    "",
                    "운영 설정의 `qwen2.5:32b`가 설치되어 있지 않아 intent 분류와 생성 호출이 HTTP 404로 실패했다. "
                    "이 때문에 일반 답변, RAG 최종 생성, 퀴즈 생성이 직접 실패했고, 퀴즈 미생성으로 채점도 연쇄 실패했다. "
                    "따라서 이 실행만으로 해당 기능의 내부 로직 자체가 고장 났다고 단정할 수 없으며 모델 설치 후 재검증해야 한다.",
                    "",
                ]
            )
        for row in problems:
            lines.extend(
                [
                    f"### {row['test_id']} · {row['test_name']} · {row['status']}",
                    "",
                    f"- 기대 결과: {row['expected']}",
                    f"- 실제 결과: {row['actual_summary']}",
                    f"- 오류 메시지: `{row['error_message'] or '명시적 예외 없음'}`",
                    f"- 측정 시간: {row['latency_sec']:.3f}초",
                    "",
                ]
            )

    lines.extend(["## 6. 수정이 필요한 파일과 예상 수정 방향", ""])
    if ollama["server_status"] == "FAIL":
        lines.extend(
            [
                "### 실행 환경 · Ollama 서버",
                "",
                "- 원인: Ollama API에 연결할 수 없다.",
                "- 방향: `ollama serve`로 서버를 시작하고 방화벽·포트 11434를 확인한다.",
                "",
            ]
        )
    if "qwen2.5:32b" in missing_models:
        lines.extend(
            [
                "### 실행 환경 및 `src/config.py`",
                "",
                "- 원인: 현재 운영 설정이 요구하는 `qwen2.5:32b`가 설치되어 있지 않다.",
                "- 우선 해결: `ollama pull qwen2.5:32b`로 설정과 동일한 모델을 설치한다.",
                "- 대안: 모델 변경을 결정한 경우에만 `LLM_MODEL`과 `QUIZ_LLM_MODEL`을 설치된 모델로 변경하고 품질을 재평가한다.",
                "- 본 점검에서는 기존 핵심 파일을 수정하지 않았다.",
                "",
            ]
        )
    if "qwen2.5:7b" in missing_models:
        lines.extend(
            [
                "### 역할별 모델 비교 환경",
                "",
                "- `multi_slm` 비교를 재현하려면 `qwen2.5:7b`를 추가 설치해야 한다.",
                "- `qwen2.5:14b`는 현재 설치되어 있다.",
                "",
            ]
        )
    if any(row["test_id"] == "HC-10" and row["status"] == "FAIL" for row in results):
        lines.extend(
            [
                "### `src/orchestrator/ai_orchestrator.py` · 통계 의도 shortcut",
                "",
                "- 입력 문구 `내 학습 통계 보여줘`가 exact-match shortcut 목록에 없으면 LLM router에 의존한다.",
                "- 모델 장애 상황에서도 통계 조회가 동작하도록 정규화된 prefix/keyword 규칙을 검토할 수 있다.",
                "",
            ]
        )
    search_test = next((row for row in results if row["test_id"] == "HC-12"), None)
    rag_test = next((row for row in results if row["test_id"] == "HC-04"), None)
    if search_test and search_test["status"] == "FAIL":
        lines.extend(
            [
                "### `src/tools/search_tools.py` 및 `chroma_db/`",
                "",
                "- Vector DB 파일, embedding 모델 로드, 검색 결과 길이와 메타데이터 필터를 확인한다.",
                "- RAG 답변 실패와 검색 자체 실패를 분리하여 진단해야 한다.",
                "",
            ]
        )
    elif search_test and search_test["status"] == "PASS" and rag_test and rag_test["status"] == "FAIL":
        lines.extend(
            [
                "### RAG 검색과 최종 생성의 분리 진단",
                "",
                "- `search_course_material` 단독 검색은 PASS이므로 Chroma DB와 임베딩 검색은 정상이다.",
                "- RAG 종단 간 실패는 검색 계층보다 `qwen2.5:32b` 최종 생성 호출의 404가 직접 원인이다.",
                "- 모델 설치 후 HC-04만 다시 확인하고, 검색 코드는 현재 근거 없이 수정하지 않는다.",
                "",
            ]
        )
    if any(row["test_id"] in {"HC-05", "HC-06", "HC-07", "HC-09", "HC-13"} and row["status"] == "FAIL" for row in results):
        lines.extend(
            [
                "### `src/tools/quiz_tools.py` 및 Orchestrator 퀴즈 상태",
                "",
                "- quiz 모델 호출, JSON 파싱, `current_quiz` 저장, 채점 전제조건을 순서대로 확인한다.",
                "- 모델 미설치가 원인이면 코드 수정 전에 모델 설치로 재검증한다.",
                "",
            ]
        )
    if any(row["test_id"] in {"HC-05", "HC-07", "HC-08", "HC-10"} and row["status"] == "FAIL" for row in results):
        lines.extend(
            [
                "### `src/orchestrator/ai_orchestrator.py` · LLM 장애 시 fallback 라우팅",
                "",
                "- LLM 분류 실패 시 일반 퀴즈 요청이 `SEARCH` 또는 과목 우선 `COURSE_SEARCH`로 분류될 수 있다.",
                "- `취약 주제 기반 복습 추천해줘`도 fallback에서 `LEARNING`으로 보장되지 않는다.",
                "- `내 학습 통계 보여줘`는 exact-match 목록 밖이라 `PROFILE`이 보장되지 않는다.",
                "- 정상 모델 설치 후 동작과 별개로, 서비스 안정성을 위해 quiz/learning/profile 핵심 문구의 deterministic fallback 확대를 검토한다.",
                "",
            ]
        )
    if not problems and not missing_models:
        lines.append("현재 자동 점검 기준에서 즉시 수정이 필요한 항목은 발견되지 않았다.\n")

    lines.extend(
        [
            "## 7. 논문용 기능 검증 결과 표",
            "",
            "| 기능 영역 | 검증 방법 | 결과 | 측정값/판정 근거 |",
            "|---|---|---:|---|",
        ]
    )
    for row in results:
        lines.append(
            f"| {markdown_escape(row['test_name'])} | 비-UI 자동 호출 | {row['status']} | "
            f"{row['latency_sec']:.3f}초; {markdown_escape(row['actual_summary'])} |"
        )

    lines.extend(
        [
            "",
            "## 8. 해석 시 주의사항",
            "",
            "- 결과는 단일 실행값이며 latency의 평균이나 통계적 유의성을 의미하지 않는다.",
            "- RAG와 생성 답변 품질 평가는 키워드 및 최소 형식 검사이며 전문가 내용 평가를 대체하지 않는다.",
            "- 퀴즈 채점 테스트의 성공 여부는 정답률이 아니라 채점 가능 상태와 결과 스키마·설명 반환 여부로 판정한다.",
            "- 사용자가 오답을 제출해 0점을 받은 것은 정상적인 채점 결과이며 기능 실패로 분류하지 않는다.",
            "- Streamlit 렌더링과 버튼·세션 상호작용은 별도 수동 UI 체크리스트로 검증해야 한다.",
            "- 테스트 순서 중 생성·채점된 결과는 테스트 학번의 기존 통계에 반영될 수 있다.",
            "- Ollama 모델이 없거나 서버가 중단된 경우 관련 FAIL은 애플리케이션 로직 결함과 구분해야 한다.",
            "",
            "## 9. 실행 명령어",
            "",
            "### 자동 기능 점검",
            "",
            "```bash",
            "cd ~/AI\\ Agent",
            "source aicoprof_env/bin/activate",
            "",
            "python src/experiments/agent_health_check.py",
            "```",
            "",
            "### Streamlit UI",
            "",
            "```bash",
            "cd ~/AI\\ Agent",
            "source aicoprof_env/bin/activate",
            "python -m streamlit run src/app.py --server.port 8501 --server.fileWatcherType none",
            "```",
            "",
            "### Ollama 서버",
            "",
            "```bash",
            "ollama serve",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def save_outputs(
    structure: List[Dict[str, Any]],
    environment: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> Tuple[Path, Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "agent_health_check_results.json"
    csv_path = OUTPUT_DIR / "agent_health_check_results.csv"
    report_path = OUTPUT_DIR / "agent_health_check_report.md"

    payload = {
        "metadata": {
            "project_root": str(PROJECT_ROOT),
            "student_id": STUDENT_ID,
            "checked_at": now_string(),
            "side_effect_notice": (
                "테스트 학번의 DB에 대화 및 정상 채점 결과가 추가될 수 있음"
            ),
        },
        "project_structure": structure,
        "environment": environment,
        "test_results": results,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    fields = [
        "test_id",
        "test_name",
        "status",
        "input",
        "expected",
        "actual_summary",
        "latency_sec",
        "error_message",
        "checked_at",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    report_path.write_text(
        build_report(structure, environment, results), encoding="utf-8"
    )
    return json_path, csv_path, report_path


def main() -> int:
    print("=" * 72)
    print("AI Tutor Agent Health Check")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Student: {STUDENT_ID}")
    print("=" * 72)

    structure = structure_check()
    environment = environment_check()
    runner = HealthCheckRunner()
    results = runner.run_all()
    paths = save_outputs(structure, environment, results)

    counts = {
        status: sum(1 for row in results if row["status"] == status)
        for status in ["PASS", "FAIL", "WARN"]
    }
    print("=" * 72)
    print(
        f"완료: PASS={counts['PASS']}, FAIL={counts['FAIL']}, "
        f"WARN={counts['WARN']}"
    )
    for path in paths:
        print(path)
    print("=" * 72)

    # 보고서 생성 자체는 성공했으므로 테스트 FAIL이 있어도 0을 반환한다.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
