"""
02_baseline_eval.py
파인튜닝 전 Qwen/Qwen2.5-3B-Instruct 모델의 Intent 분류 성능을 평가합니다.

실행 예시:
    python scripts/02_baseline_eval.py

요구사항:
    - HuggingFace에서 Qwen/Qwen2.5-3B-Instruct 모델 다운로드
    - data/test_intent.jsonl 읽기
    - 각 샘플에 대해 모델 추론
    - 출력이 유효한 JSON인지 검사
    - 성능 지표 계산 (intent, topic, topic_source, clarification accuracy, JSON valid rate)
    - outputs/baseline_results.json에 저장

출력:
    - outputs/baseline_results.json
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings("ignore")

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print("✓ PyTorch와 Transformers 로드 성공")
except ImportError as e:
    print(f"❌ 필수 패키지 누락: {e}")
    print("실행: pip install -r requirements_slm.txt")
    exit(1)

# 프로젝트 경로
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 모델 설정
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

def check_gpu():
    """GPU 사용 가능 여부 확인"""
    if torch.cuda.is_available():
        print(f"✓ GPU 사용 가능: {torch.cuda.get_device_name(0)}")
        return True
    else:
        print("⚠️  GPU를 사용할 수 없습니다. CPU 모드로 실행합니다.")
        print("   (매우 느릴 수 있습니다)")
        return False

def load_model(model_name: str, use_gpu: bool):
    """모델과 토크나이저 로드"""
    print(f"\n🔄 모델 로드 중: {model_name}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if use_gpu:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                device_map="cpu"
            )
        
        print(f"✓ 모델 로드 완료")
        return tokenizer, model
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        print(f"   {model_name}을 HuggingFace에서 다운로드할 수 없습니다.")
        print("   인터넷 연결 또는 모델 이름을 확인하세요.")
        exit(1)

def load_test_data(test_file: Path) -> List[Dict[str, Any]]:
    """테스트 데이터 로드"""
    samples = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

def parse_model_output(output_text: str) -> Tuple[Dict[str, Any], bool, str]:
    """모델 출력에서 JSON 추출 시도
    
    Returns:
        (parsed_dict, is_valid, raw_json_str)
    """
    try:
        # JSON 패턴 찾기: 첫 { 부터 마지막 } 까지
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
            json_str = output_text[start_idx:end_idx+1]
            result = json.loads(json_str)
            return result, True, json_str
        return None, False, ""
    except json.JSONDecodeError as e:
        # 파싱 실패했지만 JSON 부분 반환
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx:end_idx+1]
            return None, False, json_str
        return None, False, ""

def normalize_prediction(pred: Dict[str, Any]) -> Dict[str, Any]:
    """예측값 정규화
    
    - intent: strip + upper()
    - topic_source: strip + lower()
    - topic: 빈 문자열 → None
    - needs_clarification: "true"/"false" 문자열 → boolean
    - 없는 key → None
    """
    if pred is None:
        return {
            "intent": None,
            "topic": None,
            "topic_source": None,
            "needs_clarification": None
        }
    
    normalized = {}
    
    # intent 정규화
    intent = pred.get("intent")
    if isinstance(intent, str):
        intent = intent.strip().upper()
    normalized["intent"] = intent if intent else None
    
    # topic 정규화
    topic = pred.get("topic")
    if isinstance(topic, str):
        topic = topic.strip()
        topic = topic if topic else None
    normalized["topic"] = topic if topic else None
    
    # topic_source 정규화
    topic_source = pred.get("topic_source")
    if isinstance(topic_source, str):
        topic_source = topic_source.strip().lower()
    normalized["topic_source"] = topic_source if topic_source else None
    
    # needs_clarification 정규화
    clarification = pred.get("needs_clarification")
    if isinstance(clarification, str):
        clarification = clarification.strip().lower()
        if clarification in ("true", "1", "yes"):
            clarification = True
        elif clarification in ("false", "0", "no"):
            clarification = False
        else:
            clarification = None
    normalized["needs_clarification"] = clarification
    
    return normalized

def predict_intent(sample: Dict[str, Any], tokenizer, model, use_gpu: bool) -> Tuple[Dict[str, Any], bool, str]:
    """단일 샘플에 대한 Intent 분류 예측
    
    Returns:
        (pred_output, is_valid, raw_response)
    """
    instruction = sample["instruction"]
    user_input = sample["input"]
    
    # 강화된 프롬프트 구성: instruction과 명확한 JSON 형식 지시
    prompt = f"""{instruction}

입력: {user_input}

반드시 다음 JSON 포맷으로만 응답하세요:
{{
  "intent": "...",
  "topic": ...,
  "topic_source": "...",
  "needs_clarification": true/false
}}

응답:"""
    
    try:
        # 토크나이징
        inputs = tokenizer(prompt, return_tensors="pt")
        if use_gpu:
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # 추론 (짧은 응답 생성)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 출력 디코딩
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 프롬프트 뒤 부분만 추출
        response = response.replace(prompt, "").strip()
        
        # JSON 파싱
        pred_output, is_valid, _ = parse_model_output(response)
        
        return pred_output, is_valid, response
    except Exception as e:
        return None, False, f"Error: {str(e)}"

def calculate_metrics(test_samples: List[Dict[str, Any]], 
                     predictions: List[Tuple[Dict, bool, str]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """평가 지표 계산 및 샘플별 상세 정보 반환
    
    Returns:
        (metrics_dict, predictions_list)
    """
    
    intent_correct = 0
    topic_correct = 0
    topic_source_correct = 0
    clarification_correct = 0
    json_valid = 0
    total = len(test_samples)
    topic_count = 0  # topic이 필요한 샘플 수
    
    predictions_list = []
    
    for i, sample in enumerate(test_samples):
        pred_output, is_valid, raw_response = predictions[i]
        
        # 정답 출력 파싱
        ground_truth_output = sample["output"]
        ground_truth = json.loads(ground_truth_output)
        ground_truth_normalized = normalize_prediction(ground_truth)
        
        # 예측값 정규화
        pred_normalized = normalize_prediction(pred_output)
        
        # JSON 유효성
        json_valid_count = 1 if is_valid else 0
        if is_valid:
            json_valid += 1
        
        # Intent 정확도
        intent_match = pred_normalized.get("intent") == ground_truth_normalized.get("intent")
        if intent_match:
            intent_correct += 1
        
        # Topic 정확도 (topic이 있는 경우만)
        topic_match = False
        if ground_truth_normalized.get("topic") is not None:
            topic_count += 1
            topic_match = pred_normalized.get("topic") == ground_truth_normalized.get("topic")
            if topic_match:
                topic_correct += 1
        
        # Topic Source 정확도 (topic이 있는 경우만)
        topic_source_match = False
        if ground_truth_normalized.get("topic") is not None:
            topic_source_match = pred_normalized.get("topic_source") == ground_truth_normalized.get("topic_source")
            if topic_source_match:
                topic_source_correct += 1
        
        # Clarification 정확도
        clarification_match = pred_normalized.get("needs_clarification") == ground_truth_normalized.get("needs_clarification")
        if clarification_match:
            clarification_correct += 1
        
        # 샘플별 상세 정보 저장
        prediction_record = {
            "input": sample["input"],
            "gold": ground_truth_normalized,
            "raw_prediction": raw_response,
            "parsed_prediction": pred_normalized,
            "json_valid": is_valid,
            "intent_match": intent_match,
            "topic_match": topic_match,
            "topic_source_match": topic_source_match,
            "clarification_match": clarification_match
        }
        predictions_list.append(prediction_record)
    
    # 지표 계산
    metrics = {
        "total_samples": total,
        "json_valid_count": json_valid,
        "json_valid_rate": round(json_valid / total * 100, 2) if total > 0 else 0,
        
        "intent_correct": intent_correct,
        "intent_accuracy": round(intent_correct / total * 100, 2) if total > 0 else 0,
        
        "topic_correct": topic_correct,
        "topic_valid_count": topic_count,
        "topic_accuracy": round(topic_correct / topic_count * 100, 2) if topic_count > 0 else 0,
        
        "topic_source_correct": topic_source_correct,
        "topic_source_accuracy": round(topic_source_correct / topic_count * 100, 2) if topic_count > 0 else 0,
        
        "clarification_correct": clarification_correct,
        "clarification_accuracy": round(clarification_correct / total * 100, 2) if total > 0 else 0,
    }
    
    return metrics, predictions_list

def save_results(metrics: Dict[str, Any], output_file: Path):
    """결과 저장"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    return output_file

def save_predictions(predictions_list: List[Dict[str, Any]], output_file: Path):
    """샘플별 예측 상세 정보 저장"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for pred_record in predictions_list:
            f.write(json.dumps(pred_record, ensure_ascii=False) + '\n')
    
    return output_file

def main():
    print("\n" + "="*60)
    print("파인튜닝 전 (Baseline) Intent 분류 평가")
    print("="*60)
    
    # GPU 확인
    use_gpu = check_gpu()
    
    # 모델 로드
    tokenizer, model = load_model(MODEL_NAME, use_gpu)
    model.eval()
    
    # 테스트 데이터 로드
    test_file = DATA_DIR / "test_intent.jsonl"
    if not test_file.exists():
        print(f"❌ 테스트 파일을 찾을 수 없습니다: {test_file}")
        print("   먼저 scripts/01_generate_intent_dataset.py를 실행하세요.")
        exit(1)
    
    test_samples = load_test_data(test_file)
    print(f"✓ 테스트 데이터 로드: {len(test_samples)}개 샘플")
    
    # 예측 수행
    print("\n🔄 예측 진행 중...")
    predictions = []
    for idx, sample in enumerate(test_samples):
        if (idx + 1) % max(1, len(test_samples) // 10) == 0 or idx == 0:
            print(f"  [{idx+1}/{len(test_samples)}]")
        
        pred_output, is_valid, raw_response = predict_intent(sample, tokenizer, model, use_gpu)
        predictions.append((pred_output, is_valid, raw_response))
    
    # 지표 계산
    print("\n📊 평가 지표 계산 중...")
    metrics, predictions_list = calculate_metrics(test_samples, predictions)
    
    # 결과 출력
    print("\n" + "="*60)
    print("📈 Baseline 평가 결과")
    print("="*60)
    print(f"총 샘플: {metrics['total_samples']}")
    print(f"JSON 유효율: {metrics['json_valid_rate']}% ({metrics['json_valid_count']}/{metrics['total_samples']})")
    print(f"Intent 정확도: {metrics['intent_accuracy']}% ({metrics['intent_correct']}/{metrics['total_samples']})")
    print(f"Topic 정확도: {metrics['topic_accuracy']}% ({metrics['topic_correct']}/{metrics['topic_valid_count']})")
    print(f"Topic Source 정확도: {metrics['topic_source_accuracy']}% ({metrics['topic_source_correct']}/{metrics['topic_valid_count']})")
    print(f"Clarification 정확도: {metrics['clarification_accuracy']}% ({metrics['clarification_correct']}/{metrics['total_samples']})")
    print("="*60)
    
    # 결과 저장
    results_file = OUTPUT_DIR / "baseline_results.json"
    results_file = save_results(metrics, results_file)
    
    predictions_file = OUTPUT_DIR / "baseline_predictions.jsonl"
    predictions_file = save_predictions(predictions_list, predictions_file)
    
    # 최종 출력
    print("\n✅ Baseline 평가 완료!")
    print("\n📁 생성된 파일:")
    print(f"  - Results: {results_file}")
    print(f"  - Predictions: {predictions_file}")
    print("\n📊 주요 지표:")
    print(f"  - JSON Valid Rate: {metrics['json_valid_rate']}%")
    print(f"  - Intent Accuracy: {metrics['intent_accuracy']}%")

if __name__ == "__main__":
    main()
