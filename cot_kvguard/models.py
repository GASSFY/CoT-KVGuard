"""Model-specific accessors used by the fake-quantization reference path."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelAdapter:
    model_id: str
    num_layers: int
    num_kv_heads: int
    head_dim: int

    def validate(self, model) -> None:
        config = model.config
        actual = (
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.hidden_size // config.num_attention_heads,
        )
        expected = (self.num_layers, self.num_kv_heads, self.head_dim)
        if actual != expected:
            raise ValueError(f"Expected model geometry {expected}, got {actual}")


DEEPSEEK_R1_DISTILL_LLAMA_8B = ModelAdapter(
    model_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    num_layers=32,
    num_kv_heads=8,
    head_dim=128,
)


def get_adapter(model_id: str) -> ModelAdapter:
    if model_id == DEEPSEEK_R1_DISTILL_LLAMA_8B.model_id:
        return DEEPSEEK_R1_DISTILL_LLAMA_8B
    raise ValueError(f"No fake-quant adapter registered for {model_id}")
