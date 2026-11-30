"""Native MiniMind-3o Thinker backbone adapter for TestForge."""

from .configuration_minimind_o import MiniMindOmniConfig
from .modeling_minimind_o import (
    MMAudioProjector,
    MMVisionProjector,
    MiniMindOmniThinkerModel,
    load_minimind_o_projectors,
)


def register_minimind_o_auto() -> None:
    from transformers import AutoConfig, AutoModel

    AutoConfig.register("minimind-o", MiniMindOmniConfig, exist_ok=True)
    AutoModel.register(MiniMindOmniConfig, MiniMindOmniThinkerModel, exist_ok=True)


register_minimind_o_auto()

__all__ = [
    "MMAudioProjector",
    "MMVisionProjector",
    "MiniMindOmniConfig",
    "MiniMindOmniThinkerModel",
    "load_minimind_o_projectors",
    "register_minimind_o_auto",
]
