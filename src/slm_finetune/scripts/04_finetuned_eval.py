"""
04_finetuned_eval.py
파인튜닝된 Qwen2.5-3B Intent 분류 모델의 성능을 평가합니다.

실행 예시:
    python scripts/04_finetuned_eval.py

요구사항:
    - Qwen/Qwen2.5-3B-Instruct 베이스 모델 다운로드
    - adapters/qwen2_5_3b_intent_lora/ LoRA adapter 로드
    - data/test_intent.jsonl 평가
    - 베이스라인(02_baseline_eval.py)과 동일한 지표 계산
    - outputs/finetuned_results.json 저장

출력:
    - outputs/finetuned_results.json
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
    from peft import PeftModel
    print("✓ PyTorch, Transformers, PEFT 로드 성공")
except ImportError as e:
    print(f"❌ 필수 패키지 누락: {e}")
    print("실행: pip install -r requirements_slm.txt")
    exit(1)

# 프로젝트 경로
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ADAPTER_DIR = PROJECT_ROOT / "adapters" / "qwen2_5_3b_intent_lora"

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

def load_model_with_lora(model_name: str, adapter_path: Path, use_gpu: bool):
    """베이스 모델과 LoRA adapter 로드"""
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
        
        # LoRA adapter 로드
        print(f"🔄 LoRA adapter 로드 중: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        
        # 추론을 위해 merge
        model = model.merge_and_unload()
        
        print(f"✓ 모델 + LoRA adapter 로드 완료")
        return tokenizer, model
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        print(f"\n⚠️  LoRA adapter를 찾을 수 없습니다: {adapter_path}")
        print("   먼저 scripts/03_train_lora.py를 실행하여 어댑터를 학습하세요.")
        exit(1)

def load_test_data(test_file: Path) -> List[Dict[str, Any]]:
    """테스트 데이터 로드"""
    samples = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

def parse_model_output(output_text: str) -> Tuple[Dict[str, Any], bool]:
    """모델 출력에서 JSON 추출 시도"""
    try:
        # JSON 패턴 찾기
        start_idx = output_text.find('{')
        end_idx = output_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = output_text[start_idx:end_idx+1]
            result = json.loads(json_str)
            return result, True
        return None, False
    except json.JSONDecodeError:
        return None, False

def predict_intent(sample: Dict[str, Any], tokenizer, model, use_gpu: bool) -> Tuple[Dict[str, Any], bool]:
    """단일 샘플에 대한 Intent 분류 예측"""
    instruction = sample["instruction"]
    user_input = sample["input"]
    
    # 프롬프트 구성
    prompt = f"{instruction}\n입력: {user_input}\n출력:"
    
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
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        # 출력 디코딩
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 프롬프트 뒤 부분만 추출
        response = response.replace(prompt, "").strip()
        
        # JSON 파싱
        pred_output, is_valid = parse_model_output(response)
        
        return pred_output, is_valid
    except Exception as e:
        print(f"  ⚠️  예측 오류: {e}")
        return None, False

def calculate_metrics(test_samples: List[Dict[str, Any]], 
                     predictions: List[Tuple[Dict, bool]]) -> Dict[str, Any]:
    """평가 지표 계산"""
    
    intent_correct = 0
    topic_correct = 0
    topic_source_correct = 0
    clarification_correct = 0
    json_valid = 0
    total = len(test_samples)
    topic_count = 0  # topic이 필요한 샘플 수
    
    for i, sample in enumerate(test_samples):
        pred_output, is_valid = predictions[i]
        
        # JSON 유효성
        if is_valid:
            json_valid += 1
        
        # 정답 출력 파싱
        ground_truth = json.loads(sample["output"])
        
        if pred_output is not None:
            # Intent 정확도
            if pred_output.get("intent") == ground_truth.get("intent"):
                intent_correct += 1
            
            # Topic 정확도 (topic이 있는 경우만)
            if ground_truth.get("topic") is not None:
                topic_count += 1
                if pred_output.get("topic") == ground_truth.get("topic"):
                    topic_correct += 1
            
            # Topic Source 정확도 (topic이 있는 경우만)
            if ground_truth.get("topic") is not None:
                if pred_output.get("topic_source") == ground_truth.get("topic_source"):
                    topic_source_correct += 1
            
            # Clarification 정확도
            if pred_output.get("needs_clarification") == ground_truth.get("needs_clarification"):
                clarification_correct += 1
    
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
    
    return metrics

def save_results(metrics: Dict[str, Any], output_file: Path):
    """결과 저장"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 결과 저장: {output_file}")

def main():
    print("\n" + "="*60)
    print("파인튜닝 후 (Fine-tuned) Intent 분류 평가")
    print("="*60)
    
    # GPU 확인
    use_gpu = check_gpu()
    
    # LoRA adapter 확인
    if not ADAPTER_DIR.exists():
        print(f"\n❌ LoRA adapter를 찾을 수 없습니다: {ADAPTER_DIR}")
        print("   먼저 scripts/03_train_lora.py를 실행하세요.")
        exit(1)
    
    # 모델 로드
    tokenizer, model = load_model_with_lora(MODEL_NAME, ADAPTER_DIR, use_gpu)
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
        
        pred_output, is_valid = predict_intent(sample, tokenizer, model, use_gpu)
        predictions.append((pred_output, is_valid))
    
    # 지표 계산
    print("\n📊 평가 지표 계산 중...")
    metrics = calculate_metrics(test_samples, predictions)
    
    # 결과 출력
    print("\n" + "="*60)
    print("📈 파인튜닝 후 평가 결과")
    print("="*60)
    print(f"총 샘플: {metrics['total_samples']}")
    print(f"JSON 유효율: {metrics['json_valid_rate']}% ({metrics['json_valid_count']}/{metrics['total_samples']})")
    print(f"Intent 정확도: {metrics['intent_accuracy']}% ({metrics['intent_correct']}/{metrics['total_samples']})")
    print(f"Topic 정확도: {metrics['topic_accuracy']}% ({metrics['topic_correct']}/{metrics['topic_valid_count']})")
    print(f"Topic Source 정확도: {metrics['topic_source_accuracy']}% ({metrics['topic_source_correct']}/{metrics['topic_valid_count']})")
    print(f"Clarification 정확도: {metrics['clarification_accuracy']}% ({metrics['clarification_correct']}/{metrics['total_samples']})")
    print("="*60)
    
    # 결과 저장
    output_file = OUTPUT_DIR / "finetuned_results.json"
    save_results(metrics, output_file)
    
    print("✅ 파인튜닝 후 평가 완료!")
    print(f"\n📍 다음 단계:")
    print(f"   python scripts/05_compare_results.py")

if __name__ == "__main__":
    main()
