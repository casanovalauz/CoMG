"""Unified Policy Controller pi_theta with LoRA, Qwen3 thinking-off support, and GRPO logprobs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from comg.prompts.controller_prompts import SYSTEM_INSTRUCTION
from configs.config import LoRAConfig, ModelConfig


@dataclass
class GenerationResult:
    """Output of a single controller action decision."""

    text: str
    sequence_logprob: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0


class UnifiedPolicyController:
    """Unified single-agent policy controller pi_theta(a_t | s_t) (Section 4 & Appendix D).

    Supports:
      - Open-source backbones: Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Qwen3-4B, Qwen3-8B
      - Explicit `enable_thinking=False` for Qwen3 chat templates
      - LoRA adapters on W_q, W_k, W_v, W_o (rank=16, alpha=32, dropout=0.05)
      - Differentiable per-token log-probs & exact KL against frozen pi_ref for GRPO
      - Optional OpenAI-compatible/vLLM serving endpoint for fast evaluation
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        lora_cfg: Optional[LoRAConfig] = None,
        adapter_path: Optional[str | Path] = None,
        load_for_training: bool = False,
    ) -> None:
        self.model_cfg = model_cfg
        self.lora_cfg = lora_cfg or LoRAConfig()
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.load_for_training = load_for_training

        self.tokenizer: Any = None
        self.model: Any = None
        self.ref_model: Any = None
        self._openai_client: Any = None

        # Efficiency telemetry (Table 3)
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_inference_seconds: float = 0.0
        self.total_calls: int = 0

        if model_cfg.use_vllm_server and model_cfg.api_base_url:
            self._init_openai_client()
        else:
            self._init_hf_model()

    def _init_openai_client(self) -> None:
        from openai import OpenAI

        self._openai_client = OpenAI(
            api_key=self.model_cfg.api_key,
            base_url=self.model_cfg.api_base_url,
        )

    def _resolve_dtype(self) -> Any:
        import torch

        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping.get(self.model_cfg.torch_dtype, torch.bfloat16)

    def _init_hf_model(self) -> None:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_cfg.backbone_name,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = self._resolve_dtype()
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_cfg.backbone_name,
            torch_dtype=dtype,
            device_map=self.model_cfg.device_map,
            trust_remote_code=True,
        )
        base_model.config.use_cache = self.model_cfg.use_kv_cache

        if self.adapter_path and Path(self.adapter_path).exists():
            self.model = PeftModel.from_pretrained(
                base_model,
                self.adapter_path,
                is_trainable=self.load_for_training,
            )
        elif self.load_for_training:
            peft_cfg = LoraConfig(
                r=self.lora_cfg.rank,
                lora_alpha=self.lora_cfg.alpha,
                lora_dropout=self.lora_cfg.dropout,
                target_modules=list(self.lora_cfg.target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(base_model, peft_cfg)
        else:
            self.model = base_model

        if not self.load_for_training:
            self.model.eval()

    def build_reference_model(self) -> Any:
        """Create a frozen copy of the SFT warm-start policy pi_ref for KL regularization (Eq. 5)."""
        import copy

        if self.model is None:
            raise RuntimeError("HF model must be loaded to instantiate frozen reference policy pi_ref.")
        ref = copy.deepcopy(self.model)
        ref.eval()
        for param in ref.parameters():
            param.requires_grad = False
        self.ref_model = ref
        return ref

    def format_chat_prompt(self, user_prompt: str) -> str:
        """Format system + user prompt with Qwen3 `enable_thinking=False` compliance."""
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_prompt},
        ]
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if "qwen3" in self.model_cfg.backbone_name.lower():
                kwargs["enable_thinking"] = self.model_cfg.enable_thinking
            try:
                return self.tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return self.tokenizer.apply_chat_template(messages, **kwargs)
        return f"System: {SYSTEM_INSTRUCTION}\n\nUser:\n{user_prompt}\n\nAssistant:\n"

    def generate_action(self, user_prompt: str, training: bool = False) -> GenerationResult:
        """Sample a_t ~ pi(.|s_t) (train: T=0.7, top-p=0.95; eval: greedy T=0.0)."""
        start_t = time.perf_counter()

        if self._openai_client is not None:
            temperature = self.model_cfg.train_temperature if training else self.model_cfg.eval_temperature
            extra_body: Dict[str, Any] = {}
            if "qwen3" in self.model_cfg.backbone_name.lower():
                extra_body["chat_template_kwargs"] = {"enable_thinking": self.model_cfg.enable_thinking}
            resp = self._openai_client.chat.completions.create(
                model=self.model_cfg.backbone_name,
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=self.model_cfg.train_top_p if training else 1.0,
                max_tokens=self.model_cfg.max_new_tokens,
                extra_body=extra_body or None,
            )
            elapsed = time.perf_counter() - start_t
            text = resp.choices[0].message.content or ""
            p_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0)
            self._record_telemetry(p_tok, c_tok, elapsed)
            return GenerationResult(
                text=text,
                sequence_logprob=0.0,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_sec=elapsed,
            )

        import torch

        formatted = self.format_chat_prompt(user_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        do_sample = training and self.model_cfg.train_temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.model_cfg.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": self.model_cfg.use_kv_cache,
            "return_dict_in_generate": True,
            "output_scores": training,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.model_cfg.train_temperature
            gen_kwargs["top_p"] = self.model_cfg.train_top_p

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        if was_training:
            self.model.train()

        gen_ids = outputs.sequences[0, prompt_len:]
        completion_len = int(gen_ids.shape[0])
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Compute exact unwarped pi_{theta_old} log-prob matching compute_sequence_logprob_and_kl
        # so importance ratio rho_{g,t} = 1.0 identically when theta == theta_old.
        seq_logprob = 0.0
        if training and text:
            with torch.no_grad():
                old_lp_tensor, _ = self.compute_sequence_logprob_and_kl(
                    user_prompt=user_prompt,
                    response_text=text,
                    ref_model=None,
                )
                seq_logprob = float(old_lp_tensor.item())

        elapsed = time.perf_counter() - start_t
        self._record_telemetry(prompt_len, completion_len, elapsed)
        return GenerationResult(
            text=text,
            sequence_logprob=seq_logprob,
            prompt_tokens=prompt_len,
            completion_tokens=completion_len,
            latency_sec=elapsed,
        )

    def compute_sequence_logprob_and_kl(
        self,
        user_prompt: str,
        response_text: str,
        ref_model: Optional[Any] = None,
    ) -> Tuple[Any, Any]:
        """Compute differentiable mean token log-prob under pi_theta and KL(pi_theta || pi_ref).

        Used directly in Eq. (5) for GRPO policy ratio rho_{g,t} and KL regularization.
        """
        import torch
        import torch.nn.functional as F

        formatted_prompt = self.format_chat_prompt(user_prompt)
        prompt_ids = self.tokenizer(formatted_prompt, add_special_tokens=False)["input_ids"]
        resp_ids = self.tokenizer(response_text, add_special_tokens=False)["input_ids"]
        if self.tokenizer.eos_token_id is not None:
            resp_ids = resp_ids + [self.tokenizer.eos_token_id]

        device = next(self.model.parameters()).device
        full_ids = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=device)
        prompt_len = len(prompt_ids)
        resp_len = len(resp_ids)
        if prompt_len == 0 or resp_len == 0:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, zero

        logits = self.model(input_ids=full_ids, use_cache=False).logits
        # Shift logits so position i predicts token i+1
        resp_logits = logits[:, prompt_len - 1 : prompt_len + resp_len - 1, :]
        target_ids = full_ids[:, prompt_len : prompt_len + resp_len]

        log_probs = F.log_softmax(resp_logits, dim=-1)
        token_logprobs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        mean_logprob = token_logprobs.mean()

        kl_div = torch.tensor(0.0, device=device)
        active_ref = ref_model if ref_model is not None else self.ref_model
        if active_ref is not None:
            with torch.no_grad():
                ref_logits = active_ref(input_ids=full_ids, use_cache=False).logits
                ref_resp_logits = ref_logits[:, prompt_len - 1 : prompt_len + resp_len - 1, :]
                ref_log_probs = F.log_softmax(ref_resp_logits, dim=-1)
            # Token-level KL: sum_v pi_theta(v) * (log pi_theta(v) - log pi_ref(v))
            probs = log_probs.exp()
            kl_per_token = (probs * (log_probs - ref_log_probs)).sum(dim=-1)
            kl_div = kl_per_token.mean()

        return mean_logprob, kl_div

    def save_adapter(self, save_dir: str | Path) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        if self.model is not None:
            self.model.save_pretrained(str(save_path))
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(save_path))

    def _record_telemetry(self, prompt_tokens: int, completion_tokens: int, elapsed: float) -> None:
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_inference_seconds += elapsed
        self.total_calls += 1

    def reset_telemetry(self) -> None:
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_inference_seconds = 0.0
        self.total_calls = 0

    def get_telemetry(self) -> Dict[str, float]:
        return {
            "total_calls": float(self.total_calls),
            "prompt_tokens": float(self.total_prompt_tokens),
            "completion_tokens": float(self.total_completion_tokens),
            "total_tokens": float(self.total_prompt_tokens + self.total_completion_tokens),
            "total_time_sec": self.total_inference_seconds,
            "total_time_min": self.total_inference_seconds / 60.0,
        }
