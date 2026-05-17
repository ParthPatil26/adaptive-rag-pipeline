"""
src/llm/inference.py
---------------------
Loads the fine-tuned QLoRA adapter on top of the base LLaMA model
and exposes a simple generate() interface used by the FastAPI server.
"""

import os
import time
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)


class LLMInference:
    """
    Singleton-style inference wrapper that loads the base model once
    and merges the LoRA adapter for efficient generation.
    """

    def __init__(
        self,
        base_model: str = os.getenv("HF_MODEL_NAME", "meta-llama/Llama-3.2-3B"),
        adapter_path: str = os.getenv("ADAPTER_PATH", "models/qlora-adapter"),
        device: str = "auto",
        max_new_tokens: int = 256,
    ):
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None

        self._load(device)

    def _load(self, device: str) -> None:
        logger.info(f"Loading tokenizer from {self.base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model,
            token=os.getenv("HF_TOKEN"),
            trust_remote_code=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # left-pad for batched generation

        logger.info("Loading 4-bit quantized base model...")
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            quantization_config=BNB_CONFIG,
            device_map=device,
            token=os.getenv("HF_TOKEN"),
            trust_remote_code=True,
        )

        logger.info(f"Loading LoRA adapter from {self.adapter_path}")
        self.model = PeftModel.from_pretrained(base, self.adapter_path)
        self.model.eval()
        logger.info("Model ready for inference")

    @torch.inference_mode()
    def generate(self, prompts: List[str], max_new_tokens: int | None = None) -> List[str]:
        """
        Generate responses for a batch of prompts.
        Returns one response string per prompt.
        """
        max_new_tokens = max_new_tokens or self.max_new_tokens
        t0 = time.perf_counter()

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.model.device)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,           # greedy decoding for deterministic output
            temperature=1.0,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # Decode only the newly generated tokens (skip the prompt)
        prompt_len = inputs["input_ids"].shape[1]
        responses = self.tokenizer.batch_decode(
            output_ids[:, prompt_len:], skip_special_tokens=True
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"Batch of {len(prompts)} generated in {elapsed_ms:.1f}ms")

        return [r.strip() for r in responses]


# ------------------------------------------------------------------
# Singleton instance (imported by FastAPI)
# ------------------------------------------------------------------

_llm: LLMInference | None = None


def get_llm() -> LLMInference:
    global _llm
    if _llm is None:
        _llm = LLMInference()
    return _llm
