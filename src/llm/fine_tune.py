# llm/fine_tune.py
# QLoRA fine-tuning script for LLaMA-3.2-3B
# uses 4-bit NF4 quantization + LoRA adapters to fit in GPU memory
# reference: https://arxiv.org/abs/2305.14314 (QLoRA paper)
#
# usage:
#   python src/llm/fine_tune.py --dataset_path data/train.jsonl --num_epochs 3

import os
import argparse
import json
from pathlib import Path

import torch
import mlflow
import mlflow.pytorch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer
from evaluate import load as load_metric
from dotenv import load_dotenv

load_dotenv()


# lora config - r=16 worked better than r=8 in my experiments
# higher rank = more params = slower but better quality
LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    bias="none",
)

# 4-bit NF4 quantization - this is what makes it fit on a single GPU
BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,  # double quant saves a bit more memory
)


def load_jsonl_dataset(path: str) -> Dataset:
    # expects: {"instruction": ..., "context": ..., "response": ...}
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    def format_record(r):
        # format must match what we use at inference time
        text = (
            f"### Instruction:\n{r['instruction']}\n\n"
            f"### Context:\n{r.get('context', '')}\n\n"
            f"### Answer:\n{r['response']}"
        )
        return {"text": text}

    dataset = Dataset.from_list([format_record(r) for r in records])
    print(f"[fine_tune] loaded {len(dataset)} training examples from {path}")
    return dataset


def compute_rouge(trainer, eval_dataset, tokenizer) -> dict:
    rouge = load_metric("rouge")
    predictions, references = [], []

    # only eval on first 50 examples to save time
    for sample in eval_dataset.select(range(min(50, len(eval_dataset)))):
        inputs = tokenizer(
            sample["text"].split("### Answer:")[0] + "### Answer:",
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(trainer.model.device)

        with torch.no_grad():
            outputs = trainer.model.generate(
                **inputs, max_new_tokens=128, do_sample=False
            )

        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        ref = sample["text"].split("### Answer:")[-1].strip()
        predictions.append(pred)
        references.append(ref)

    scores = rouge.compute(predictions=predictions, references=references)
    return {k: round(v, 4) for k, v in scores.items()}


def fine_tune(args):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(args.mlflow_experiment)

    with mlflow.start_run(run_name=f"qlora-{args.model_name.split('/')[-1]}") as run:
        print(f"[fine_tune] mlflow run: {run.info.run_id}")

        mlflow.log_params({
            "model_name": args.model_name,
            "lora_r": LORA_CONFIG.r,
            "lora_alpha": LORA_CONFIG.lora_alpha,
            "lora_dropout": LORA_CONFIG.lora_dropout,
            "quant_type": "nf4",
            "double_quant": True,
            "learning_rate": args.learning_rate,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
        })

        print(f"[fine_tune] loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            token=os.getenv("HF_TOKEN"),
            trust_remote_code=True,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        print(f"[fine_tune] loading 4-bit quantized model...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=BNB_CONFIG,
            device_map="auto",
            token=os.getenv("HF_TOKEN"),
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LORA_CONFIG)
        model.print_trainable_parameters()

        dataset = load_jsonl_dataset(args.dataset_path)
        split = dataset.train_test_split(test_size=0.1, seed=42)

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.num_epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            learning_rate=args.learning_rate,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none",
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
            dataset_text_field="text",
            max_seq_length=512,
            tokenizer=tokenizer,
        )

        print("[fine_tune] starting training...")
        train_result = trainer.train()

        mlflow.log_metrics({
            "train_loss": train_result.training_loss,
            "train_runtime_s": train_result.metrics.get("train_runtime", 0),
            "samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
        })

        print("[fine_tune] computing rouge scores...")
        rouge_scores = compute_rouge(trainer, split["test"], tokenizer)
        mlflow.log_metrics(rouge_scores)
        print(f"[fine_tune] rouge: {rouge_scores}")

        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(output_path))
        tokenizer.save_pretrained(str(output_path))

        mlflow.log_artifacts(str(output_path), artifact_path="qlora-adapter")
        print(f"[fine_tune] adapter saved to {output_path} and logged to mlflow")

    return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default=os.getenv("HF_MODEL_NAME", "meta-llama/Llama-3.2-3B"))
    parser.add_argument("--dataset_path", default="data/train.jsonl")
    parser.add_argument("--output_dir", default="models/qlora-adapter")
    parser.add_argument("--mlflow_experiment", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "rag-finetuning"))
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    run_id = fine_tune(args)
    print(f"\ndone. mlflow run id: {run_id}")
