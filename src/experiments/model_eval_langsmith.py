"""
AI Tutor Agent 모델 최적화 평가 스크립트

목적:
1) 단일 32B 구조와 역할별 다중 SLM 구조를 같은 질문 세트로 비교
2) intent 분류 정확도, 응답 지연시간, RAG 근거성, 답변 관련성, 퀴즈 품질을 정량화
3) 결과를 CSV/JSON으로 저장하고, 선택적으로 LangSmith에 trace/dataset을 남김

실행 위치:
cd ~/AI\\ Agent
source aicoprof_env/bin/activate
python src/experiments/model_eval_langsmith.py --dataset src/experiments/eval_dataset_sample.json

필요 패키지:
pip install langchain-ollama langsmith pandas python-dotenv scikit-learn
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
except Exception as e:
    raise RuntimeError(
        "langchain_ollama/langchain_core 패키지가 필요합니다.\n"
        "설치: pip install langchain-ollama langchain-core"
    ) from e

try:
    from langsmith import traceable, Client
except Exception:
    traceable = None
    Client = None

try:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )
except Exception as e:
    raise RuntimeError(
        "논문용 intent 분류 지표 계산에 scikit-learn 패키지가 필요합니다.\n"
        "설치: pip install scikit-learn"
    ) from e


# ──────────────────────────────────────────────
# 0. 프로젝트 경로 설정
# ──────────────────────────────────────────────

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parents[1] if THIS_FILE.parent.name == "experiments" else THIS_FILE.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if load_dotenv:
    load_dotenv(PROJECT_ROOT / ".env")


# ──────────────────────────────────────────────
# 1. 평가 설정
# ──────────────────────────────────────────────

ALLOWED_INTENTS = [
    "COURSE_SEARCH",      # 수업자료 기반 RAG 답변
    "QUIZ_GENERATION",   # 퀴즈 생성
    "QUIZ_GRADING",      # 퀴즈 채점
    "LEARNING_PATH",     # 학습 추천
    "PROFILE_QUERY",     # 통계/기록 조회
    "GENERAL_HELP",      # 일반 구현/개념 조언
]


@dataclass
class ArchitectureConfig:
    name: str
    router_model: str
    rag_model: str
    quiz_model: str
    general_model: str
    judge_model: str
    fallback_model: Optional[str] = None


ARCHITECTURES: Dict[str, ArchitectureConfig] = {
    "multi_slm_fallback": ArchitectureConfig(
        name="multi_slm_fallback", router_model="qwen2.5:7b",
        rag_model="qwen2.5:14b", quiz_model="qwen2.5:32b",
        general_model="qwen2.5:14b", judge_model="qwen2.5:32b",
        fallback_model="qwen2.5:32b",
    ),
    "single32b": ArchitectureConfig(
        name="single32b",
        router_model="qwen2.5:32b",
        rag_model="qwen2.5:32b",
        quiz_model="qwen2.5:32b",
        general_model="qwen2.5:32b",
        judge_model="qwen2.5:32b",
    ),
    "multi_slm": ArchitectureConfig(
        name="multi_slm",
        router_model="qwen2.5:7b",     # intent/router 전용
        rag_model="qwen2.5:14b",       # RAG 답변 전용
        quiz_model="qwen2.5:32b",      # 퀴즈 품질 우선
        general_model="qwen2.5:14b",   # 일반 답변
        judge_model="qwen2.5:32b",     # 평가는 강한 모델로 고정
    ),
}


# ──────────────────────────────────────────────
# 2. 공통 유틸
# ──────────────────────────────────────────────

def now_ms() -> float:
    return time.perf_counter() * 1000


def safe_json_extract(text: str) -> Optional[dict]:
    """LLM 응답에서 JSON 객체를 안전하게 추출합니다."""
    if not text:
        return None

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


def clamp_float(value: Any, low: float, high: float, default: float = 0.0) -> float:
    try:
        x = float(value)
        return max(low, min(high, x))
    except Exception:
        return default


def get_gpu_memory_mb() -> Optional[int]:
    """nvidia-smi가 있으면 현재 GPU 메모리 사용량(MB)을 반환합니다."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        values = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return max(values) if values else None
    except Exception:
        return None


def ollama_chat(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    llm = ChatOllama(model=model, temperature=temperature)
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])
    return response.content


def models_for_architectures(structure_names: List[str], use_judge: bool) -> List[str]:
    """선택한 구조에서 실제 사용할 Ollama 모델을 중복 없이 반환한다."""
    models: List[str] = []
    for name in structure_names:
        arch = ARCHITECTURES[name]
        candidates = [
            arch.router_model, arch.rag_model, arch.quiz_model, arch.general_model,
            arch.fallback_model,
        ]
        if use_judge:
            candidates.append(arch.judge_model)
        for model in candidates:
            if model and model not in models:
                models.append(model)
    return models


def warmup_ollama_models(models: List[str], requests_per_model: int) -> None:
    """측정 전에 모델을 메모리에 올린다. 호출 시간과 출력은 평가 결과에 넣지 않는다."""
    for model in models:
        for request_index in range(1, requests_per_model + 1):
            started = now_ms()
            ollama_chat(
                model,
                "당신은 모델 준비 상태를 확인하는 도우미입니다. 한 단어로만 답하세요.",
                "준비",
                temperature=0.0,
            )
            elapsed = (now_ms() - started) / 1000
            print(
                f"[warm-up] model={model} request={request_index}/{requests_per_model} "
                f"elapsed={elapsed:.3f}s",
                flush=True,
            )


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("dataset JSON은 list 형식이어야 합니다.")

    for i, item in enumerate(data, start=1):
        if "question" not in item:
            raise ValueError(f"{i}번째 데이터에 question 필드가 없습니다.")
        if "expected_intent" not in item:
            raise ValueError(f"{i}번째 데이터에 expected_intent 필드가 없습니다.")

    return data


# ──────────────────────────────────────────────
# 3. 프로젝트 RAG 검색 연결
# ──────────────────────────────────────────────

def search_project_material(query: str) -> str:
    """
    프로젝트의 search_course_material Tool을 사용합니다.
    실패하면 빈 context를 반환합니다.
    """
    try:
        from tools.search_tools import search_course_material
        return search_course_material.invoke({"query": query})
    except Exception as e:
        return f"[검색 실패] {e}"


# ──────────────────────────────────────────────
# 4. 모델별 작업 함수
# ──────────────────────────────────────────────

def _traceable(func):
    if traceable is None:
        return func
    return traceable(name=func.__name__)(func)


@_traceable
def classify_intent(question: str, model: str) -> Dict[str, Any]:
    system_prompt = f"""
당신은 AI Tutor Agent의 intent router입니다.
사용자 입력을 아래 intent 중 정확히 하나로 분류하세요.
반드시 JSON만 출력하세요.

[가능한 intent]
{', '.join(ALLOWED_INTENTS)}

[분류 기준]
- 수업자료/강의자료 기반의 AI/ML/RAG/강화학습 개념 설명 요청: COURSE_SEARCH
- 퀴즈를 만들어 달라는 요청, 문제 출제 요청, 4지선다 생성 요청: QUIZ_GENERATION
- 방금 문제, 내 답, 선택한 답, 정답 확인, 채점, 오답 해설 요청: QUIZ_GRADING
- 공부 방법, 복습 순서, 학습 경로, 취약 개념 추천, 자주 틀리는 주제에 대한 보완 학습 추천: LEARNING_PATH
- 내 통계, 내 기록, 학습 현황 조회: PROFILE_QUERY
- Python, pandas, Streamlit, JSON, CSV, 터미널, 가상환경, 설치, 실행, 오류 해결, 코드 예시 요청: GENERAL_HELP

[우선순위 규칙]
1. '객관식 문제 만들어줘', '퀴즈 생성', '문제 출제'가 있으면 QUIZ_GENERATION
2. '내 답', '정답인지', '채점', '방금 문제', '오답인지'가 있으면 QUIZ_GRADING
3. '복습 순서', '학습 경로', '공부 계획', '자주 틀리면', '어떤 개념부터 다시'가 있으면 LEARNING_PATH
4. '코드', '예시 코드', 'Python', 'pandas', 'Streamlit', 'JSON', 'CSV', '터미널', '가상환경', '오류'가 있으면 GENERAL_HELP
5. 단, 사용자가 '수업자료 기반으로', '강의자료에서', '자료에 따르면'을 명시하면 COURSE_SEARCH를 우선 고려

[출력 JSON]
{{
  "intent": "COURSE_SEARCH",
  "confidence": 0.0,
  "reason": "짧은 이유"
}}
"""
    user_prompt = f"사용자 입력: {question}"
    raw = ollama_chat(model, system_prompt, user_prompt, temperature=0.0)
    parsed = safe_json_extract(raw) or {}
    intent = str(parsed.get("intent", "GENERAL_HELP")).strip()
    valid_intent = intent in ALLOWED_INTENTS
    if intent not in ALLOWED_INTENTS:
        intent = "GENERAL_HELP"
    return {
        "intent": intent,
        "confidence": clamp_float(parsed.get("confidence", 0.0), 0.0, 1.0) if valid_intent else 0.0,
        "reason": str(parsed.get("reason", "")),
        "raw": raw,
    }


@_traceable
def generate_rag_answer(question: str, model: str, context: Optional[str] = None) -> Dict[str, Any]:
    if context is None:
        context = search_project_material(question)
    system_prompt = """
당신은 인공지능학과 수업자료 기반 AI Tutor입니다.
검색된 수업자료 내용을 우선 근거로 삼아 한국어로 답변하세요.
자료에 없는 내용은 추측하지 말고, 필요한 경우 '자료에서 확인되지 않음'이라고 말하세요.
답변은 개념, 구조/원리, 예시, 정리 순서로 간결하게 작성하세요.
"""
    user_prompt = f"""
[사용자 질문]
{question}

[검색된 수업자료]
{context}
"""
    answer = ollama_chat(model, system_prompt, user_prompt, temperature=0.1)
    return {"answer": answer, "context": context}


@_traceable
def generate_quiz(question: str, model: str, context: Optional[str] = None) -> Dict[str, Any]:
    if context is None:
        context = search_project_material(question)
    system_prompt = """
당신은 수업자료 기반 객관식 퀴즈 출제 도구입니다.
한국어 객관식 문제 1개를 생성하세요.
보기는 4개, 정답은 1~4 중 하나, 해설과 근거를 포함하세요.
깔끔한 Markdown 형식으로 출력하세요.
"""
    user_prompt = f"""
[요청]
{question}

[검색된 수업자료]
{context}
"""
    answer = ollama_chat(model, system_prompt, user_prompt, temperature=0.2)
    return {"answer": answer, "context": context}


@_traceable
def generate_general_answer(question: str, model: str) -> Dict[str, Any]:
    system_prompt = """
당신은 대학생을 돕는 AI Tutor입니다.
질문에 대해 단계적으로, 실무적으로, 한국어로 답변하세요.
"""
    answer = ollama_chat(model, system_prompt, question, temperature=0.2)
    return {"answer": answer, "context": ""}


@_traceable
def run_architecture(question: str, arch: ArchitectureConfig, fallback_threshold: float = 0.7) -> Dict[str, Any]:
    """단일 32B 또는 다중 SLM 구조를 한 번 실행합니다."""
    # GPU 스냅샷 수집 시간은 사용자 요청 처리 latency에서 제외한다.
    mem_before = get_gpu_memory_mb()
    total_start = now_ms()

    router_start = now_ms()
    intent_result = classify_intent(question, arch.router_model)
    router_latency_sec = (now_ms() - router_start) / 1000
    initial_confidence = intent_result.get("confidence", 0.0)
    fallback_used = bool(arch.fallback_model and initial_confidence < fallback_threshold)
    final_router_model = arch.router_model
    fallback_latency_sec = 0.0
    if fallback_used:
        final_router_model = arch.fallback_model
        fallback_start = now_ms()
        intent_result = classify_intent(question, final_router_model)
        fallback_latency_sec = (now_ms() - fallback_start) / 1000
    intent = intent_result["intent"]

    retrieval_latency_sec = 0.0
    if intent == "COURSE_SEARCH":
        retrieval_start = now_ms()
        context = search_project_material(question)
        retrieval_latency_sec = (now_ms() - retrieval_start) / 1000
        generation_start = now_ms()
        task_result = generate_rag_answer(question, arch.rag_model, context=context)
        task_model = arch.rag_model
    elif intent == "QUIZ_GENERATION":
        retrieval_start = now_ms()
        context = search_project_material(question)
        retrieval_latency_sec = (now_ms() - retrieval_start) / 1000
        generation_start = now_ms()
        task_result = generate_quiz(question, arch.quiz_model, context=context)
        task_model = arch.quiz_model
    else:
        generation_start = now_ms()
        task_result = generate_general_answer(question, arch.general_model)
        task_model = arch.general_model
    task_generation_latency_sec = (now_ms() - generation_start) / 1000

    total_latency_sec = (now_ms() - total_start) / 1000
    mem_after = get_gpu_memory_mb()

    return {
        "architecture": arch.name,
        "router_model": arch.router_model,
        "final_router_model": final_router_model,
        "fallback_used": fallback_used,
        "initial_router_confidence": initial_confidence,
        "task_model": task_model,
        "predicted_intent": intent,
        "intent_confidence": intent_result.get("confidence", 0.0),
        "intent_reason": intent_result.get("reason", ""),
        "answer": task_result.get("answer", ""),
        "context": task_result.get("context", ""),
        "router_latency_sec": round(router_latency_sec, 3),
        "fallback_latency_sec": round(fallback_latency_sec, 3),
        "retrieval_latency_sec": round(retrieval_latency_sec, 3),
        "task_generation_latency_sec": round(task_generation_latency_sec, 3),
        "total_latency_sec": round(total_latency_sec, 3),
        # 기존 결과 소비 코드와의 호환성을 위해 total latency 별칭을 유지한다.
        "latency_sec": round(total_latency_sec, 3),
        "gpu_memory_before_mb": mem_before,
        "gpu_memory_after_mb": mem_after,
    }


# ──────────────────────────────────────────────
# 5. Evaluator
# ──────────────────────────────────────────────

def keyword_hit_rate(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in keywords if str(kw).lower() in answer_lower)
    return round(hits / len(keywords), 3)


@_traceable
def judge_answer_relevance(question: str, answer: str, judge_model: str) -> float:
    system_prompt = """
당신은 답변 품질 평가자입니다.
질문과 답변의 관련성을 1~5점으로 평가하세요.
반드시 JSON만 출력하세요.

점수 기준:
1 = 질문과 거의 무관
3 = 일부 관련 있으나 부족
5 = 질문 의도에 매우 적절

출력: {"score": 1, "reason": "..."}
"""
    user_prompt = f"[질문]\n{question}\n\n[답변]\n{answer}"
    raw = ollama_chat(judge_model, system_prompt, user_prompt, temperature=0.0)
    parsed = safe_json_extract(raw) or {}
    return clamp_float(parsed.get("score", 0), 1.0, 5.0, default=0.0)


@_traceable
def judge_rag_faithfulness(question: str, answer: str, context: str, judge_model: str) -> float:
    if not context or context.startswith("[검색 실패]"):
        return 0.0

    system_prompt = """
당신은 RAG 답변의 근거성을 평가하는 평가자입니다.
답변이 제공된 검색 문맥(context)에 의해 뒷받침되는 정도를 0~1 사이 점수로 평가하세요.
반드시 JSON만 출력하세요.

0 = 문맥과 무관하거나 환각이 많음
0.5 = 일부 근거 있음
1 = 대부분 문맥에 충실함

출력: {"score": 0.0, "reason": "..."}
"""
    user_prompt = f"""
[질문]
{question}

[검색 문맥]
{context[:6000]}

[답변]
{answer}
"""
    raw = ollama_chat(judge_model, system_prompt, user_prompt, temperature=0.0)
    parsed = safe_json_extract(raw) or {}
    return clamp_float(parsed.get("score", 0), 0.0, 1.0, default=0.0)


@_traceable
def judge_quiz_quality(question: str, answer: str, judge_model: str) -> float:
    system_prompt = """
당신은 객관식 퀴즈 품질 평가자입니다.
생성된 퀴즈가 명확하고, 보기 4개가 적절하며, 정답/해설이 타당한지 1~5점으로 평가하세요.
반드시 JSON만 출력하세요.

1 = 문제로 사용하기 어려움
3 = 사용 가능하지만 개선 필요
5 = 명확하고 교육적으로 적절함

출력: {"score": 1, "reason": "..."}
"""
    user_prompt = f"[퀴즈 요청]\n{question}\n\n[생성 결과]\n{answer}"
    raw = ollama_chat(judge_model, system_prompt, user_prompt, temperature=0.0)
    parsed = safe_json_extract(raw) or {}
    return clamp_float(parsed.get("score", 0), 1.0, 5.0, default=0.0)


def evaluate_one(example: Dict[str, Any], arch: ArchitectureConfig, use_judge: bool = True,
                 run_id: int = 1, fallback_threshold: float = 0.7,
                 warmup_enabled: bool = False, warmup_requests: int = 0,
                 ollama_models_used: Optional[List[str]] = None) -> Dict[str, Any]:
    question = example["question"]
    expected_intent = example["expected_intent"]
    task_type = example.get("task_type", expected_intent)
    keywords = example.get("keywords", [])

    result = run_architecture(question, arch, fallback_threshold)
    answer = result["answer"]
    context = result["context"]

    intent_correct = int(result["predicted_intent"] == expected_intent)
    hit_rate = keyword_hit_rate(answer, keywords)

    relevance = None
    faithfulness = None
    quiz_quality = None

    if use_judge:
        relevance = judge_answer_relevance(question, answer, arch.judge_model)
        if task_type == "COURSE_SEARCH" or result["predicted_intent"] == "COURSE_SEARCH":
            faithfulness = judge_rag_faithfulness(question, answer, context, arch.judge_model)
        if task_type == "QUIZ_GENERATION" or result["predicted_intent"] == "QUIZ_GENERATION":
            quiz_quality = judge_quiz_quality(question, answer, arch.judge_model)

    return {
        "run_id": run_id,
        "structure": arch.name,
        "question_id": example.get("id", ""),
        "task_type": task_type,
        "question": question,
        "expected_intent": expected_intent,
        "predicted_intent": result["predicted_intent"],
        "intent_correct": intent_correct,
        "architecture": arch.name,
        "router_model": result["router_model"],
        "final_router_model": result["final_router_model"],
        "fallback_used": result["fallback_used"],
        "initial_router_confidence": result["initial_router_confidence"],
        "fallback_threshold": fallback_threshold,
        "task_model": result["task_model"],
        "router_latency_sec": result["router_latency_sec"],
        "fallback_latency_sec": result["fallback_latency_sec"],
        "retrieval_latency_sec": result["retrieval_latency_sec"],
        "task_generation_latency_sec": result["task_generation_latency_sec"],
        "total_latency_sec": result["total_latency_sec"],
        "latency_sec": result["latency_sec"],
        "keyword_hit_rate": hit_rate,
        "answer_relevance": relevance,
        "rag_faithfulness": faithfulness,
        "quiz_quality": quiz_quality,
        "error_message": "",
        "gpu_memory_before_mb": result["gpu_memory_before_mb"],
        "gpu_memory_after_mb": result["gpu_memory_after_mb"],
        "warmup_enabled": warmup_enabled,
        "warmup_requests": warmup_requests,
        "ollama_models_used": ollama_models_used or [],
        "answer_preview": answer[:300].replace("\n", " "),
    }


# ──────────────────────────────────────────────
# 6. LangSmith Dataset 업로드 선택 기능
# ──────────────────────────────────────────────

def upload_dataset_to_langsmith(dataset_name: str, examples: List[Dict[str, Any]]) -> None:
    if Client is None:
        print("[LangSmith] langsmith 패키지가 없어 dataset 업로드를 건너뜁니다.")
        return

    client = Client()

    try:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="AI Tutor Agent 단일 32B vs 다중 SLM 비교 평가 데이터셋",
        )
    except Exception:
        # 이미 있으면 이름으로 조회 시도
        dataset = client.read_dataset(dataset_name=dataset_name)

    for ex in examples:
        try:
            client.create_example(
                dataset_id=dataset.id,
                inputs={"question": ex["question"]},
                outputs={"expected_intent": ex.get("expected_intent", "")},
                metadata={
                    "id": ex.get("id", ""),
                    "task_type": ex.get("task_type", ""),
                    "keywords": ex.get("keywords", []),
                },
            )
        except Exception:
            # 중복 업로드 등은 평가 실행 자체와 무관하므로 계속 진행
            pass

    print(f"[LangSmith] Dataset 업로드/확인 완료: {dataset_name}")


# ──────────────────────────────────────────────
# 7. 결과 저장 및 요약
# ──────────────────────────────────────────────

def save_results(rows: List[Dict[str, Any]], output_dir: Path) -> Tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_eval_results.json"
    csv_path = output_dir / "model_eval_results.csv"
    summary_path = output_dir / "model_eval_summary.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(build_summary_markdown(rows), encoding="utf-8")
    (output_dir / "model_eval_statistics.json").write_text(
        json.dumps(aggregate_results(rows), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return json_path, csv_path, summary_path


METRICS = [
    "intent_correct", "latency_sec", "total_latency_sec", "router_latency_sec",
    "fallback_latency_sec", "retrieval_latency_sec", "task_generation_latency_sec",
    "keyword_hit_rate", "answer_relevance",
    "rag_faithfulness", "quiz_quality", "fallback_used",
    "gpu_memory_before_mb", "gpu_memory_after_mb",
]


def metric_stats(values):
    values = [float(v) for v in values if isinstance(v, (float, int)) and math.isfinite(v)]
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "std": stdev(values) if len(values) > 1 else None,
    }


def _ordered_labels(values):
    """기본 intent 순서를 유지하고 ERROR 등 추가 관측값은 뒤에 붙인다."""
    observed = {str(value) for value in values if value is not None}
    return [label for label in ALLOWED_INTENTS if label in observed] + sorted(
        observed.difference(ALLOWED_INTENTS)
    )


def classification_metrics(rows):
    """한 구조/회차의 분류 지표와 intent별 지표, confusion matrix를 계산한다."""
    valid_rows = [
        row for row in rows
        if row.get("expected_intent") is not None and row.get("predicted_intent") is not None
    ]
    if not valid_rows:
        return {
            "n": 0, "accuracy": None, "macro_precision": None,
            "macro_recall": None, "macro_f1": None, "macro_labels": [],
            "per_intent": {}, "confusion_matrix": {"labels": [], "matrix": []},
        }

    y_true = [str(row["expected_intent"]) for row in valid_rows]
    y_pred = [str(row["predicted_intent"]) for row in valid_rows]

    # Macro 평균은 정답 데이터에 실제로 존재하는 클래스만 대상으로 한다.
    # ERROR 같은 예측 전용 값은 해당 정답 클래스의 recall/accuracy에 반영되고,
    # confusion matrix에는 별도 열로 보존된다.
    macro_labels = _ordered_labels(y_true)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=macro_labels, average="macro", zero_division=0,
    )

    observed_extras = sorted(set(y_true + y_pred).difference(ALLOWED_INTENTS))
    # 중간 저장 시 한 클래스만 수집된 상태에서도 matrix 축을 고정해 경고와 표 변화 방지
    report_labels = list(ALLOWED_INTENTS) + observed_extras
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=report_labels, average=None, zero_division=0,
    )
    per_intent = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(report_labels)
    }
    matrix = confusion_matrix(y_true, y_pred, labels=report_labels)
    return {
        "n": len(valid_rows),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "macro_labels": macro_labels,
        "per_intent": per_intent,
        "confusion_matrix": {
            "labels": report_labels,
            "matrix": [[int(value) for value in matrix_row] for matrix_row in matrix.tolist()],
        },
    }


def fallback_metrics(rows, structure):
    """Fallback 구조에서 문항 수, 발생 횟수, 발생률(%)을 계산한다."""
    total = len(rows)
    applicable = structure == "multi_slm_fallback"
    fallback_count = sum(row.get("fallback_used") is True for row in rows)
    return {
        "applicable": applicable,
        "fallback_count": fallback_count if applicable else 0,
        "total_questions": total,
        "fallback_rate_percent": (fallback_count / total * 100.0) if applicable and total else None,
    }


def run_statistics(rows, structure):
    """논문 반복 실험에서 요구하는 한 회차의 대표값을 계산한다."""
    cls = classification_metrics(rows)
    fallback = fallback_metrics(rows, structure)
    return {
        "total_questions": len(rows),
        "error_count": sum(bool(row.get("error_message")) for row in rows),
        "accuracy": cls["accuracy"],
        "macro_precision": cls["macro_precision"],
        "macro_recall": cls["macro_recall"],
        "macro_f1": cls["macro_f1"],
        "average_router_latency_sec": metric_stats([row.get("router_latency_sec") for row in rows])["mean"],
        "average_fallback_latency_sec": metric_stats([row.get("fallback_latency_sec") for row in rows])["mean"],
        "average_retrieval_latency_sec": metric_stats([row.get("retrieval_latency_sec") for row in rows])["mean"],
        "average_task_generation_latency_sec": metric_stats([
            row.get("task_generation_latency_sec") for row in rows
        ])["mean"],
        "average_total_latency_sec": metric_stats([
            row.get("total_latency_sec", row.get("latency_sec")) for row in rows
        ])["mean"],
        # 기존 statistics JSON 필드 호환용 별칭
        "average_latency_sec": metric_stats([row.get("latency_sec") for row in rows])["mean"],
        "fallback_count": fallback["fallback_count"],
        "fallback_rate_percent": fallback["fallback_rate_percent"],
        "answer_relevance": metric_stats([row.get("answer_relevance") for row in rows])["mean"],
        "rag_faithfulness": metric_stats([row.get("rag_faithfulness") for row in rows])["mean"],
        "quiz_quality": metric_stats([row.get("quiz_quality") for row in rows])["mean"],
        "classification": cls,
    }


def aggregate_results(rows):
    """문항 전체 통계와 회차별 평균의 표본 표준편차(ddof=1)를 구분한다."""
    result = {}
    groups = []
    for structure in dict.fromkeys(row["structure"] for row in rows):
        structure_rows = [row for row in rows if row["structure"] == structure]
        thresholds = sorted({row.get("fallback_threshold") for row in structure_rows})
        if structure == "multi_slm_fallback" and len(thresholds) > 1:
            groups.extend((f"{structure} (threshold={threshold:g})", structure, threshold)
                          for threshold in thresholds)
        else:
            groups.append((structure, structure, None))

    for group_name, structure, threshold in groups:
        subset = [row for row in rows if row["structure"] == structure]
        if threshold is not None:
            subset = [row for row in subset if row.get("fallback_threshold") == threshold]
        runs = sorted(set(row["run_id"] for row in subset))
        per_run = {
            str(run): {
                metric: metric_stats([row.get(metric) for row in subset if row["run_id"] == run])
                for metric in METRICS
            } for run in runs
        }
        detailed_runs = {
            str(run): run_statistics(
                [row for row in subset if row["run_id"] == run], structure
            )
            for run in runs
        }
        repeated_metric_names = [
            "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "average_latency_sec", "average_router_latency_sec",
            "average_fallback_latency_sec", "average_retrieval_latency_sec",
            "average_task_generation_latency_sec", "average_total_latency_sec",
            "fallback_count", "fallback_rate_percent", "answer_relevance",
            "rag_faithfulness", "quiz_quality",
        ]
        repeated_experiment = {
            metric: metric_stats([
                detailed_runs[str(run)].get(metric) for run in runs
            ])
            for metric in repeated_metric_names
        }
        repeated_experiment["ddof"] = 1
        result[group_name] = {
            "structure": structure,
            "fallback_threshold": threshold,
            "rows": len(subset),
            "errors": sum(bool(row.get("error_message")) for row in subset),
            "pooled": {metric: metric_stats([row.get(metric) for row in subset]) for metric in METRICS},
            "classification": classification_metrics(subset),
            "fallback": fallback_metrics(subset, structure),
            "run_statistics": detailed_runs,
            "repeated_experiment": repeated_experiment,
            # 아래 두 키는 기존 statistics JSON 소비 코드와의 호환성을 위해 유지한다.
            "per_run": per_run,
            "across_run_means": {
                metric: metric_stats([per_run[str(run)][metric]["mean"] for run in runs])
                for metric in METRICS
            },
        }
    return result


def _mean_std_cell(stat, scale=1.0, suffix="", digits=3):
    if not stat or stat.get("mean") is None:
        return "N/A"
    mean_text = f'{stat["mean"] * scale:.{digits}f}'
    if stat.get("std") is None:
        return f"{mean_text}{suffix} (SD N/A)"
    return f'{mean_text} ± {stat["std"] * scale:.{digits}f}{suffix}'


def _value_cell(value, scale=1.0, suffix="", digits=3):
    if value is None:
        return "N/A"
    return f"{value * scale:.{digits}f}{suffix}"


def build_summary_markdown(rows):
    warmup_enabled = any(bool(row.get("warmup_enabled")) for row in rows)
    warmup_requests = sorted({int(row.get("warmup_requests", 0)) for row in rows})
    models_used = []
    for row in rows:
        for model in row.get("ollama_models_used", []):
            if model not in models_used:
                models_used.append(model)
    lines = [
        "# AI Tutor 모델 최적화 비교 평가", "",
        "## 비교 구조", "",
        "| 구조 | 첫 router | fallback router | RAG | 퀴즈 | 일반 답변 |",
        "|---|---|---|---|---|---|",
        "| single32b | 32B | 없음 | 32B | 32B | 32B |",
        "| multi_slm | 7B | 없음 | 14B | 32B | 14B |",
        "| multi_slm_fallback | 7B | confidence < threshold일 때 32B | 14B | 32B | 14B |", "",
        "모델 계열: qwen2.5. fallback은 router만 재분류하며 task 모델 배치는 multi_slm과 같다.", "",
        f"실행 회차: {sorted(set(r['run_id'] for r in rows))}",
        f"fallback threshold: {sorted(set(r['fallback_threshold'] for r in rows))}",
        f"warm-up 사용: {'예' if warmup_enabled else '아니오'}",
        f"모델별 warm-up 요청 수: {warmup_requests}",
        f"Ollama 모델: {', '.join(models_used) if models_used else '기록 없음'}", "",
        "## 논문용 모델 구조 비교표", "",
        "| 구조 | Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg Latency | Fallback Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    stats = aggregate_results(rows)
    for name, data in stats.items():
        repeated = data["repeated_experiment"]
        fallback_cell = _mean_std_cell(repeated["fallback_rate_percent"], suffix="%", digits=1)
        lines.append(
            f'| {name} | {_mean_std_cell(repeated["accuracy"], 100, "%", 1)} | '
            f'{_mean_std_cell(repeated["macro_precision"], 100, "%", 1)} | '
            f'{_mean_std_cell(repeated["macro_recall"], 100, "%", 1)} | '
            f'{_mean_std_cell(repeated["macro_f1"], 100, "%", 1)} | '
            f'{_mean_std_cell(repeated["average_latency_sec"], suffix=" s", digits=3)} | '
            f'{fallback_cell} |'
        )

    lines += [
        "", "반복 회차가 2회 이상이면 `평균 ± 표본 표준편차(ddof=1)`로 표시한다. "
        "Fallback Rate는 `multi_slm_fallback`에만 적용된다.",
        "", "## 구조별 단계 Latency", "",
        "| 구조 | Router Latency | Fallback Latency | Retrieval Latency | Generation Latency | Total Latency |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, data in stats.items():
        repeated = data["repeated_experiment"]
        lines.append(
            f'| {name} | {_mean_std_cell(repeated["average_router_latency_sec"], suffix=" s")} | '
            f'{_mean_std_cell(repeated["average_fallback_latency_sec"], suffix=" s")} | '
            f'{_mean_std_cell(repeated["average_retrieval_latency_sec"], suffix=" s")} | '
            f'{_mean_std_cell(repeated["average_task_generation_latency_sec"], suffix=" s")} | '
            f'{_mean_std_cell(repeated["average_total_latency_sec"], suffix=" s")} |'
        )

    sweep_rows = [
        (data["fallback_threshold"], data)
        for data in stats.values()
        if data.get("structure") == "multi_slm_fallback"
        and data.get("fallback_threshold") is not None
    ]
    if sweep_rows:
        lines += [
            "", "## Fallback Threshold Sweep", "",
            "| Threshold | Accuracy | Macro F1 | Avg Latency | Fallback Count | Fallback Rate |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for threshold, data in sorted(sweep_rows):
            repeated = data["repeated_experiment"]
            lines.append(
                f'| {threshold:g} | {_mean_std_cell(repeated["accuracy"], 100, "%", 1)} | '
                f'{_mean_std_cell(repeated["macro_f1"], 100, "%", 1)} | '
                f'{_mean_std_cell(repeated["average_total_latency_sec"], suffix=" s")} | '
                f'{_mean_std_cell(repeated["fallback_count"], digits=1)} | '
                f'{_mean_std_cell(repeated["fallback_rate_percent"], suffix="%", digits=1)} |'
            )

    lines += [
        "", "## 회차별 성능", "",
        "| 구조 | Run | N | Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg Latency(s) | Fallback 수 | Fallback Rate | Answer Relevance | RAG Faithfulness | Quiz Quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in stats.items():
        for run_id, run in data["run_statistics"].items():
            lines.append(
                f'| {name} | {run_id} | {run["total_questions"]} | '
                f'{_value_cell(run["accuracy"], 100, "%", 1)} | '
                f'{_value_cell(run["macro_precision"], 100, "%", 1)} | '
                f'{_value_cell(run["macro_recall"], 100, "%", 1)} | '
                f'{_value_cell(run["macro_f1"], 100, "%", 1)} | '
                f'{_value_cell(run["average_latency_sec"])} | {run["fallback_count"]} | '
                f'{_value_cell(run["fallback_rate_percent"], suffix="%", digits=1)} | '
                f'{_value_cell(run["answer_relevance"])} | '
                f'{_value_cell(run["rag_faithfulness"])} | '
                f'{_value_cell(run["quiz_quality"])} |'
            )

    lines += ["", "## 품질 지표 반복 실험 통계", "",
              "| 구조 | Answer Relevance | RAG Faithfulness | Quiz Quality |",
              "|---|---:|---:|---:|"]
    for name, data in stats.items():
        repeated = data["repeated_experiment"]
        lines.append(
            f'| {name} | {_mean_std_cell(repeated["answer_relevance"])} | '
            f'{_mean_std_cell(repeated["rag_faithfulness"])} | '
            f'{_mean_std_cell(repeated["quiz_quality"])} |'
        )

    lines += ["", "## 구조별 Confusion Matrix", ""]
    for name, data in stats.items():
        cm = data["classification"]["confusion_matrix"]
        labels = cm["labels"]
        lines += [f"### {name}", ""]
        if not labels:
            lines += ["분류 결과가 없습니다.", ""]
            continue
        lines.append("| Actual \\ Predicted | " + " | ".join(labels) + " |")
        lines.append("|---|" + "---:|" * len(labels))
        for label, matrix_row in zip(labels, cm["matrix"]):
            lines.append(f"| {label} | " + " | ".join(str(value) for value in matrix_row) + " |")
        lines.append("")

    lines += ["## 구조별 intent 성능", ""]
    for name, data in stats.items():
        lines += [f"### {name}", "", "| Intent | Precision | Recall | F1 | Support |",
                  "|---|---:|---:|---:|---:|"]
        for intent, values in data["classification"]["per_intent"].items():
            lines.append(
                f'| {intent} | {values["precision"]:.3f} | {values["recall"]:.3f} | '
                f'{values["f1"]:.3f} | {values["support"]} |'
            )
        lines.append("")

    lines += ["## 전체 문항 분포 및 유효 표본 수", "",
              "| 구조 | 지표 | 유효 n | 평균 | 표본 표준편차 |",
              "|---|---|---:|---:|---:|"]
    for name, data in stats.items():
        for metric, values in data["pooled"].items():
            lines.append(f'| {name} | {metric} | {values["n"]} | {values["mean"]} | {values["std"]} |')
    lines += [
        "", "## 평가 해석 및 재현 조건", "",
        "- 표준편차는 ddof=1이며 유효 표본이 1개 이하면 N/A이다. 미평가 값은 null로 저장하며 평균에서 제외한다.",
        "- Macro Precision/Recall/F1은 정답 데이터에 등장한 intent를 동일 가중치로 평균한다. zero division은 0으로 처리한다.",
        "- Intent 정확도와 Confusion Matrix는 ERROR 예측을 오분류로 포함한다. ERROR 등 예측 전용 label은 matrix 열에도 표시한다.",
        "- total latency에는 router, fallback 재분류, 검색과 task 생성 시간이 포함된다. judge 호출 시간과 GPU 스냅샷 수집 시간은 제외된다.",
        "- retrieval latency는 실제 문서 검색을 수행하는 COURSE_SEARCH와 QUIZ_GENERATION 경로에서 측정한다.",
        "- 단계별 latency 합계와 total latency는 Python 제어 흐름 등의 작은 오버헤드 때문에 완전히 같지 않을 수 있다.",
        "- confidence는 모델 자기보고 값이며 보정된 확률이 아니다. threshold와 fallback 사용률을 함께 해석해야 한다.",
        "- GPU memory before/after는 GPU 전체 사용량 스냅샷이며 모델 단독 peak VRAM을 의미하지 않는다.",
        "- nvidia-smi 주기 샘플링은 측정 부하와 다른 프로세스 사용량 혼입 문제가 있어 이번 단계에서는 구현하지 않았다.",
        "- warm-up을 사용하면 선택 구조의 중복 없는 모델을 먼저 호출하며, 그 호출 시간은 평가 결과에 포함하지 않는다.",
        "- 반복 회차마다 구조 순서를 순환한다. 각 구조 내 문항 순서는 고정이다.",
        "- 이 실험은 운영 Agent 전체 검증이 아니다. 채점·추천·프로필 의도는 기존 평가 방식대로 general 모델 경로를 사용한다.",
        "- RAG/퀴즈 지표는 해당 기대 태스크 또는 예측 태스크에 적용된다. 구조마다 유효 표본 수가 달라질 수 있다.",
        "- --no-judge에서는 품질 지표가 null이다. 전체 답변 품질이나 학습 효과를 정확도만으로 단정하지 않는다.",
        "", "## 실행 명령어", "",
        "```bash",
        "cd ~/AI\\ Tutor\\ Agent",
        "source aicoprof_env/bin/activate",
        "python src/experiments/model_eval_langsmith.py \\",
        "  --dataset src/experiments/eval_dataset_ai_tutor_core_53.json \\",
        "  --structures single32b multi_slm multi_slm_fallback \\",
        "  --repeat 3 \\",
        "  --warmup-requests 1 \\",
        "  --fallback-threshold 0.7 \\",
        "  --output-dir outputs/model_eval_fallback",
        "```", "",
        "빠른 동작 점검에는 --repeat 1 --no-judge를 사용할 수 있다. 위 명령은 실행 예시이다.", "",
    ]
    if any(r.get("error_message") for r in rows):
        lines += ["## 실행 오류", ""]
        for row in rows:
            if row.get("error_message"):
                lines.append(f'- run={row["run_id"]}, {row["structure"]}, {row["question_id"]}: {row["error_message"]}')
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="outputs/model_eval_fallback")
    parser.add_argument("--structures", "--architectures", dest="structures", nargs="+",
                        default=["single32b", "multi_slm", "multi_slm_fallback"],
                        choices=list(ARCHITECTURES))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fallback-threshold", type=float, default=0.7)
    parser.add_argument("--fallback-thresholds", type=float, nargs="+")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--upload-langsmith-dataset", action="store_true")
    parser.add_argument("--langsmith-dataset-name", default="ai-tutor-model-optimization")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if not 0 <= args.fallback_threshold <= 1:
        parser.error("--fallback-threshold must be between 0 and 1")
    if args.fallback_thresholds and any(not 0 <= value <= 1 for value in args.fallback_thresholds):
        parser.error("all --fallback-thresholds values must be between 0 and 1")
    if args.fallback_thresholds and len(set(args.fallback_thresholds)) != len(args.fallback_thresholds):
        parser.error("--fallback-thresholds must not contain duplicates")
    if args.fallback_thresholds and args.structures != ["multi_slm_fallback"]:
        parser.error("--fallback-thresholds requires --structures multi_slm_fallback")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be >= 0")
    if len(set(args.structures)) != len(args.structures):
        parser.error("--structures must not contain duplicates")
    examples = load_dataset(Path(args.dataset))
    if not examples:
        parser.error("dataset must not be empty")
    for idx, example in enumerate(examples, 1):
        example.setdefault("id", f"question_{idx:04d}")
        if example["expected_intent"] not in ALLOWED_INTENTS:
            parser.error(f"Unknown expected_intent: {example['expected_intent']}")
    if len({ex["id"] for ex in examples}) != len(examples):
        parser.error("question ids must be unique")
    if args.upload_langsmith_dataset:
        upload_dataset_to_langsmith(args.langsmith_dataset_name, examples)
    thresholds = args.fallback_thresholds or [args.fallback_threshold]
    warmup_requests = args.warmup_requests or (1 if args.warmup else 0)
    warmup_enabled = warmup_requests > 0
    ollama_models_used = models_for_architectures(args.structures, not args.no_judge)
    if warmup_enabled:
        warmup_ollama_models(ollama_models_used, warmup_requests)
    rows = []
    output_dir = Path(args.output_dir)
    # 실패/중단 시에도 완료된 문항의 결과를 보존한다.
    for fallback_threshold in thresholds:
        for run_id in range(1, args.repeat + 1):
            offset = (run_id - 1) % len(args.structures)
            order = args.structures[offset:] + args.structures[:offset]
            for name in order:
                arch = ARCHITECTURES[name]
                for idx, example in enumerate(examples, 1):
                    print(
                        f"[threshold {fallback_threshold:g}] [run {run_id}/{args.repeat}] "
                        f"{name} {idx}/{len(examples)} {example['id']}",
                        flush=True,
                    )
                    try:
                        row = evaluate_one(
                            example, arch, not args.no_judge, run_id, fallback_threshold,
                            warmup_enabled, warmup_requests, ollama_models_used,
                        )
                    except Exception as exc:
                        row = {
                            "run_id": run_id, "structure": name, "question_id": example["id"],
                            "question": example["question"], "expected_intent": example["expected_intent"],
                            "predicted_intent": "ERROR", "intent_correct": 0,
                            "router_model": arch.router_model, "final_router_model": None,
                            "fallback_used": None, "task_model": None,
                            "task_type": example.get("task_type", example["expected_intent"]),
                            "router_latency_sec": None, "fallback_latency_sec": None,
                            "retrieval_latency_sec": None, "task_generation_latency_sec": None,
                            "total_latency_sec": None, "latency_sec": None,
                            "keyword_hit_rate": None, "answer_relevance": None,
                            "rag_faithfulness": None, "quiz_quality": None,
                            "gpu_memory_before_mb": None, "gpu_memory_after_mb": None,
                            "initial_router_confidence": None,
                            "fallback_threshold": fallback_threshold,
                            "warmup_enabled": warmup_enabled,
                            "warmup_requests": warmup_requests,
                            "ollama_models_used": ollama_models_used,
                            "error_message": f"{type(exc).__name__}: {exc}",
                        }
                    rows.append(row)
                    save_results(rows, output_dir)
                    print(
                        f"  intent={row['predicted_intent']} fallback={row['fallback_used']} "
                        f"total_latency={row['total_latency_sec']}",
                        flush=True,
                    )
    print(build_summary_markdown(rows), flush=True)


if __name__ == "__main__":
    main()
