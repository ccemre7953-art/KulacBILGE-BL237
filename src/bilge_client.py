"""
KulaçBİLGE — BILGEM-AI/Bilge-9B-base 4-bit NF4 GPU çıkarım istemcisi.
Temel (base) modelin tablo/tekrar kaymasını önlemek için satır-bazlı rehberli
tamamlama (Guided Slot-Filling) ve özel StoppingCriteria kullanır.

Built with Bilge (TÜBİTAK BİLGEM - Bilge Community License 1.0).
"""

from __future__ import annotations

import gc
import os
import re
import time
from getpass import getpass
from typing import Dict, List, Optional, Tuple

import torch
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

MODEL_REPO = "BILGEM-AI/Bilge-9B-base"


def hf_secure_login(token_override: Optional[str] = None) -> str:
    """HF_TOKEN anahtarını Colab Secrets, ortam değişkeni veya gizli getpass ile okur."""
    token = token_override
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        token = os.environ.get("HF_TOKEN")
    if not token:
        token = getpass("Hugging Face Token (HF_TOKEN) değerini yapıştırın: ").strip()
    if not token:
        raise ValueError("Hugging Face token girilmeden BİLGE modeli indirilemez.")
    login(token=token, add_to_git_credential=False)
    return "Hugging Face erişimi doğrulandı."


def gpu_vram_gb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024**3), 2)
    return 0.0


class _LineSlotStoppingCriteria(StoppingCriteria):
    """Anlamlı içerik üretildikten sonra ilk satır sonunda veya yasaklı kalıpta durur."""

    def __init__(self, tokenizer, prompt_len: int, min_chars: int = 12, extra_stops: Optional[List[str]] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.min_chars = min_chars
        self.extra_stops = extra_stops or ["###", "|---", "SIRA NO", "Örnek Tablo", "\n\n"]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[-1]) - self.prompt_len
        if gen_len < 3:
            return False
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        stripped = text.lstrip(" \t\r\n")
        if len(stripped) >= self.min_chars and "\n" in stripped:
            return True
        for st in self.extra_stops:
            if st in text:
                return True
        return False


def _sanitize_slot_line(raw: str) -> str:
    """Satır sonu, Markdown tablo artığı veya yarım kalmış kalıpları temizler."""
    text = raw.lstrip(" \t\r\n:-")
    # İlk dolu satırı al
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    for bad in ["###", "|---", " | ", "SIRA NO", "SERİ ADI", "Örnek:", "Örneğin:", "Örneğin"]:
        if bad in first:
            first = first.split(bad)[0]
    first = re.sub(r"\.{2,}", ".", first)
    first = re.sub(r"\s+", " ", first).strip(" -|:\t,;")
    if first and first[-1] not in ".!?":
        first += "."
    return first


class BilgeSwimClient:
    """BILGEM-AI/Bilge-9B-base modelini 4-bit NF4 ile yöneten istemci."""

    def __init__(self, repo_id: str = MODEL_REPO):
        self.repo_id = repo_id
        self.tokenizer = None
        self.model = None

    def load_model(self) -> Dict[str, object]:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU aktif değil! Colab menüsünden 'Çalışma zamanı -> Çalışma zamanı türünü değiştir -> T4 GPU' seçin."
            )

        t0 = time.perf_counter()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.repo_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.repo_id,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        load_sec = round(time.perf_counter() - t0, 2)

        return {
            "model_id": self.repo_id,
            "gpu_name": torch.cuda.get_device_name(0),
            "quantization": "4-bit NF4 + Double Quant",
            "compute_dtype": str(dtype).replace("torch.", ""),
            "load_time_sec": load_sec,
            "vram_gb": gpu_vram_gb(),
        }

    def generate_slot(
        self,
        prompt: str,
        max_new_tokens: int = 75,
        temperature: float = 0.2,
        top_p: float = 0.9,
        min_chars: int = 12,
    ) -> Tuple[str, Dict[str, float]]:
        """Tek bir yapısal alanı (slot) satır sonuna kadar güvenli biçimde tamamlar."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model yüklü değil. Önce load_model() çalıştırın.")

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.model.device)
        in_len = int(inputs["input_ids"].shape[-1])

        criteria = StoppingCriteriaList(
            [_LineSlotStoppingCriteria(self.tokenizer, in_len, min_chars=min_chars)]
        )

        gen_args = dict(
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.12,
            no_repeat_ngram_size=4,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            stopping_criteria=criteria,
        )
        if temperature > 0.05:
            gen_args.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_args.update(do_sample=False)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_args)
        elapsed = max(time.perf_counter() - t0, 1e-4)

        gen_ids = out[0][in_len:]
        out_len = int(gen_ids.shape[-1])
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        cleaned = _sanitize_slot_line(raw)

        metrics = {
            "elapsed_sec": round(elapsed, 2),
            "input_tokens": in_len,
            "output_tokens": out_len,
            "tokens_per_sec": round(out_len / elapsed, 2),
            "vram_gb": gpu_vram_gb(),
        }
        return cleaned, metrics

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 90,
        temperature: float = 0.2,
        top_p: float = 0.9,
        stop_strings: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, float]]:
        """Geriye dönük uyumluluk için tek satır/slot üretimi."""
        return self.generate_slot(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def release_cache(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
