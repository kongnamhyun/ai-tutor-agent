"""
03_train_lora.py
Qwen/Qwen2.5-3B-Instruct 모델을 LoRA/QLoRA 방식으로 파인튜닝합니다.

실행 예시:
    python scripts/03_train_lora.py

요구사항:
    - HuggingFace Qwen/Qwen2.5-3B-Instruct 모델 다운로드
    - data/train_intent.jsonl과 valid_intent.jsonl 사용
    - PEFT LoRA 설정 적용
    - 4-bit quantization으로 VRAM 절감 (GPU 있을 때)
    - LoRA adapter를 adapters/qwen2_5_3b_intent_lora/에 저장
    - 학습 인자: epoch 2~3, batch_size 1~2, gradient_accumulation_steps 사용

출력:
    - adapters/qwen2_5_3b_intent_lora/adapter_config.json
    - adapters/qwen2_5_3b_intent_lora/adapter_model.bin
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import warnings
warnings.filterwarnings("ignore")

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    print("✓ 필수 패키지 로드 성공")
except ImportError as e:
    print(f"❌ 필수 패키지 누락: {e}")
    print("실행: pip install -r requirements_slm.txt")
    exit(1)

# 프로젝트 경로
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ADAPTER_DIR = PROJECT_ROOT / "adapters" / "qwen2_5_3b_intent_lora"

# 모델 설정
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# 학습 하이퍼파라미터
TRAINING_CONFIG = {
    "epochs": 2,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_steps": 10,
    "weight_decay": 0.01,
    "max_seq_length": 512,
    "save_steps": 100,
    "eval_steps": 50,
    "logging_steps": 10,
}

# LoRA 설정
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["q_proj", "v_proj"],
}


def check_gpu():
    """GPU 사용 가능 여부 확인 및 안내"""
    if torch.cuda.is_available():
        print(f"✓ GPU 사용 가능: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")
        return True
    else:
        print("❌ GPU를 사용할 수 없습니다!")
        print("\n⚠️  주의:")
        print("  - CPU 전용 모드에서는 파인튜닝이 매우 느립니다 (몇 시간 이상 소요)")
        print("  - 파인튜닝을 진행하려면 GPU 기반 환경을 사용해주세요")
        print("  - Colab (T4/V100), Lambda Labs, RunPod 등을 고려해보세요")
        print("\n💡 옵션:")
        print("  1. GPU 기반 환경에서 다시 실행")
        print("  2. 베이스라인 평가(02_baseline_eval.py)만 먼저 실행해보기")
        print("\n프로그램을 종료합니다.")
        return False


def load_model_and_tokenizer(model_name: str, use_quantization: bool = True):
    """모델과 토크나이저 로드 (4-bit quantization 옵션)"""
    print(f"\n🔄 모델 로드 중: {model_name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token

        if use_quantization:
            print("  4-bit quantization 적용 (QLoRA 모드)")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto"
            )
        else:
            print("  Full precision 모드 (LoRA)")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )

        print("✓ 모델 로드 완료")
        return tokenizer, model

    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        exit(1)


def load_intent_data(train_file: Path, valid_file: Path) -> tuple:
    """JSONL 파일에서 Intent 데이터 로드"""

    def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
        samples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
        return samples

    train_data = load_jsonl(train_file)
    valid_data = load_jsonl(valid_file)

    print(f"✓ 학습 데이터 로드: {len(train_data)}개")
    print(f"✓ 검증 데이터 로드: {len(valid_data)}개")

    return train_data, valid_data


def format_instruction_response(sample: Dict[str, Any]) -> Dict[str, str]:
    """샘플을 instruction + response 형식으로 변환"""
    instruction = sample["instruction"]
    user_input = sample["input"]
    output = sample["output"]

    text = f"{instruction}\n입력: {user_input}\n출력: {output}"

    return {
        "text": text,
        "input_ids": None,
        "attention_mask": None,
        "labels": None
    }


def preprocess_function(examples, tokenizer, max_seq_length):
    """토크나이징 및 전처리"""
    texts = examples["text"]

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
        return_tensors=None,
    )

    tokenized["labels"] = tokenized["input_ids"].copy()

    return tokenized


def prepare_datasets(
    train_data: List[Dict],
    valid_data: List[Dict],
    tokenizer,
    max_seq_length: int
):
    """데이터셋 준비"""

    train_formatted = [format_instruction_response(d) for d in train_data]
    valid_formatted = [format_instruction_response(d) for d in valid_data]

    train_dataset = Dataset.from_dict({
        "text": [d["text"] for d in train_formatted]
    })

    valid_dataset = Dataset.from_dict({
        "text": [d["text"] for d in valid_formatted]
    })

    def preprocess_fn(examples):
        return preprocess_function(examples, tokenizer, max_seq_length)

    train_dataset = train_dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=["text"],
        desc="Preprocessing train data"
    )

    valid_dataset = valid_dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=["text"],
        desc="Preprocessing valid data"
    )

    return train_dataset, valid_dataset


def main():
    print("\n" + "=" * 60)
    print("LoRA 파인튜닝: Qwen2.5-3B Intent 분류")
    print("=" * 60)

    # GPU 확인
    if not check_gpu():
        exit(1)

    # 모델 로드
    use_quantization = True
    tokenizer, model = load_model_and_tokenizer(MODEL_NAME, use_quantization)

    # LoRA 설정
    print("\n⚙️  LoRA 설정 적용")
    lora_config = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
        task_type=LORA_CONFIG["task_type"],
        target_modules=LORA_CONFIG["target_modules"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 데이터 로드
    train_file = DATA_DIR / "train_intent.jsonl"
    valid_file = DATA_DIR / "valid_intent.jsonl"

    if not train_file.exists() or not valid_file.exists():
        print("❌ 데이터 파일을 찾을 수 없습니다")
        print("   먼저 scripts/01_generate_intent_dataset.py를 실행하세요")
        exit(1)

    train_data, valid_data = load_intent_data(train_file, valid_file)

    # 데이터셋 준비
    print("\n🔄 데이터셋 전처리 중...")
    train_dataset, valid_dataset = prepare_datasets(
        train_data,
        valid_data,
        tokenizer,
        TRAINING_CONFIG["max_seq_length"]
    )

    # 학습 인자
    output_dir = PROJECT_ROOT / "outputs" / "training_logs"
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=TRAINING_CONFIG["epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["batch_size"],
        per_device_eval_batch_size=TRAINING_CONFIG["batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        warmup_steps=TRAINING_CONFIG["warmup_steps"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        save_steps=TRAINING_CONFIG["save_steps"],
        eval_steps=TRAINING_CONFIG["eval_steps"],
        logging_steps=TRAINING_CONFIG["logging_steps"],

        # transformers 최신 버전 호환:
        # 기존 evaluation_strategy 대신 eval_strategy 사용
        eval_strategy="steps",

        save_strategy="steps",
        load_best_model_at_end=True,
        optim="paged_adamw_8bit",
        seed=42,
        fp16=True if torch.cuda.is_available() else False,
        report_to="none",
    )

    # Trainer 생성
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        processing_class=tokenizer,
    )

    # 학습 실행
    print("\n🚀 학습 시작...")
    print("=" * 60)
    trainer.train()
    print("=" * 60)

    # LoRA adapter 저장
    print("\n💾 LoRA adapter 저장 중...")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    print(f"✓ LoRA adapter 저장 완료: {ADAPTER_DIR}")
    print("  - adapter_config.json")
    print("  - adapter_model.bin 또는 adapter_model.safetensors")

    # 학습 요약
    print("\n" + "=" * 60)
    print("📊 학습 완료 요약")
    print("=" * 60)
    print(f"학습 에포크: {TRAINING_CONFIG['epochs']}")
    print(f"배치 크기: {TRAINING_CONFIG['batch_size']}")
    print(f"그래디언트 누적 스텝: {TRAINING_CONFIG['gradient_accumulation_steps']}")
    print(f"학습률: {TRAINING_CONFIG['learning_rate']}")
    print(f"LoRA rank: {LORA_CONFIG['r']}")
    print(f"LoRA alpha: {LORA_CONFIG['lora_alpha']}")
    print("=" * 60)

    print("\n✅ LoRA 파인튜닝 완료!")
    print("\n📍 다음 단계:")
    print("   CUDA_VISIBLE_DEVICES=1 python scripts/04_finetuned_eval.py")


if __name__ == "__main__":
    main()