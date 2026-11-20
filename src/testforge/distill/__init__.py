"""Gate 3 Multi-Teacher W-Clip Distillation, Blending, CoT-SC Budgeter & Forward-KL Loss."""

from testforge.distill.wclip_distill import (
    AtlasTeacherConfig,
    CoTSCBudgetEstimate,
    MultiTeacherScorerClient,
    blend_multi_teacher_probs_np,
    estimate_cot_sc_budget,
)

__all__ = [
    "AtlasTeacherConfig",
    "CoTSCBudgetEstimate",
    "estimate_cot_sc_budget",
    "blend_multi_teacher_probs_np",
    "MultiTeacherScorerClient",
]
