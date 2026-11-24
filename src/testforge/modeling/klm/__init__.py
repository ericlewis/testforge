"""Native FLA-accelerated KLM backbone adapter for TestForge."""

from .configuration_klm import KlmConfig
from .modeling_klm import KlmForCausalLM, KlmModel, KlmPreTrainedModel


def register_klm_auto() -> None:
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    AutoConfig.register("klm", KlmConfig, exist_ok=True)
    AutoModel.register(KlmConfig, KlmModel, exist_ok=True)
    AutoModelForCausalLM.register(KlmConfig, KlmForCausalLM, exist_ok=True)


register_klm_auto()

__all__ = ["KlmConfig", "KlmForCausalLM", "KlmModel", "KlmPreTrainedModel", "register_klm_auto"]
