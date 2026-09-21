from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from client.trainer import ClientTrainer


class LLMTrainer(ClientTrainer):
    """LoRA-backed causal language model trainer for future federated LLM work."""

    def __init__(
        self,
        model_name: str = "sshleifer/tiny-gpt2",
        lora_r: int = 4,
        lora_alpha: int = 8,
        lora_dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
        tokenizer: Any = None,
        model: Optional[torch.nn.Module] = None,
    ):
        self.model_name = model_name
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)

        base_model = model or AutoModelForCausalLM.from_pretrained(model_name)
        self.model = get_peft_model(
            base_model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
            ),
        )
        self.lora_parameter_names = [
            name for name, param in self.model.named_parameters() if param.requires_grad
        ]

    def get_lora_parameters(self) -> List[np.ndarray]:
        return [
            param.detach().cpu().numpy().copy()
            for name, param in self.model.named_parameters()
            if name in self.lora_parameter_names
        ]

    def set_lora_parameters(self, parameters: List[np.ndarray]) -> None:
        if len(parameters) != len(self.lora_parameter_names):
            raise ValueError(
                "Parameter count mismatch: "
                f"expected {len(self.lora_parameter_names)}, got {len(parameters)}"
            )

        named_parameters = dict(self.model.named_parameters())
        for name, value in zip(self.lora_parameter_names, parameters):
            param = named_parameters[name]
            if tuple(param.shape) != value.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {value.shape}"
                )
            param.data.copy_(torch.from_numpy(value).to(device=param.device, dtype=param.dtype))

    def train(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        if parameters:
            self.set_lora_parameters(parameters)
        return self.get_lora_parameters(), 0, {"trainable_parameters": len(self.lora_parameter_names)}

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        if parameters:
            self.set_lora_parameters(parameters)
        return 0.0, 0, {"trainable_parameters": len(self.lora_parameter_names)}
