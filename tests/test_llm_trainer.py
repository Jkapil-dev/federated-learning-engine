import numpy as np
from transformers import GPT2Config, GPT2LMHeadModel

from client.llm_trainer import LLMTrainer
from client.trainer import ClientTrainer


class DummyTokenizer:
    pad_token = None
    eos_token = ""


def tiny_gpt2_model():
    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
        n_embd=16,
        n_layer=1,
        n_head=2,
    )
    return GPT2LMHeadModel(config)


def test_llm_trainer_can_be_configured_without_downloading_model():
    trainer = LLMTrainer(
        tokenizer=DummyTokenizer(),
        model=tiny_gpt2_model(),
        target_modules=["c_attn"],
    )

    assert isinstance(trainer, ClientTrainer)
    assert trainer.model_name == "sshleifer/tiny-gpt2"


def test_llm_trainer_identifies_lora_parameters():
    trainer = LLMTrainer(
        tokenizer=DummyTokenizer(),
        model=tiny_gpt2_model(),
        target_modules=["c_attn"],
    )

    assert trainer.lora_parameter_names
    assert all("lora_" in name for name in trainer.lora_parameter_names)


def test_lora_parameter_conversion_roundtrip_as_numpy_arrays():
    trainer = LLMTrainer(
        tokenizer=DummyTokenizer(),
        model=tiny_gpt2_model(),
        target_modules=["c_attn"],
    )

    parameters = trainer.get_lora_parameters()
    shifted_parameters = [parameter + 1.0 for parameter in parameters]
    trainer.set_lora_parameters(shifted_parameters)
    roundtrip_parameters = trainer.get_lora_parameters()

    assert parameters
    assert all(isinstance(parameter, np.ndarray) for parameter in roundtrip_parameters)
    for expected, actual in zip(shifted_parameters, roundtrip_parameters):
        assert np.allclose(actual, expected)
