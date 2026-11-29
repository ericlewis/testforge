"""Gate 4 bounded overnight automated research orchestrator with immutable eval guardrails."""

from testforge.flywheel.adapters import (
    FreeGPUScheduler,
    GPUAllocation,
    RunHandle,
    RunPollResult,
    SealedEvalOutcome,
    SparkTestForgeTrainAdapter,
    SubprocessCommandAdapter,
    TernDecisionIndexEvalAdapter,
    TernLocalCycleAdapter,
)
from testforge.flywheel.orchestrator import (
    FlywheelOrchestrator,
    HypothesisLedger,
    HypothesisRecord,
    MultiMetricPromotionGate,
    PromotionDecision,
    ReadOnlyEvalBoundary,
)
from testforge.flywheel.turn_runner import (
    build_calibration_3k,
    compute_disagreement_mining_scores,
    diagnose_decision_index_deficits,
    register_step_one_baselines_and_turn1,
    register_wave2_experiment,
    register_wave3_experiment,
    run_mine_and_rescore,
    run_wave2_superpack_build,
    run_wave3_synth_build,
    run_when2call_turn_build,
)
from testforge.flywheel.wave3_reasoning_synth import (
    WAVE3_TASKS,
    build_wave3_reasoning_synth_pack,
)
from testforge.flywheel.toolret_hard_negatives import (
    build_toolret_hardneg_pack,
    evaluate_temperature_modes_offline,
    evaluate_toolret_checkpoint,
    rank_candidates_bm25_fts5,
    score_ranking_suite,
)
from testforge.flywheel.negation_noul_pack import (
    evaluate_negation_noul_suite,
    generate_negation_noul_eval_suite,
    generate_negation_noul_train_pack,
)
from testforge.flywheel.worker import (
    FlywheelJobRecord,
    FlywheelWorker,
    WorkerLockContentionError,
)

__all__ = [
    "FlywheelJobRecord",
    "FlywheelOrchestrator",
    "FlywheelWorker",
    "FreeGPUScheduler",
    "GPUAllocation",
    "HypothesisLedger",
    "HypothesisRecord",
    "MultiMetricPromotionGate",
    "PromotionDecision",
    "ReadOnlyEvalBoundary",
    "RunHandle",
    "RunPollResult",
    "SealedEvalOutcome",
    "SparkTestForgeTrainAdapter",
    "SubprocessCommandAdapter",
    "TernDecisionIndexEvalAdapter",
    "TernLocalCycleAdapter",
    "WAVE3_TASKS",
    "WorkerLockContentionError",
    "build_calibration_3k",
    "build_toolret_hardneg_pack",
    "build_wave3_reasoning_synth_pack",
    "compute_disagreement_mining_scores",
    "diagnose_decision_index_deficits",
    "evaluate_negation_noul_suite",
    "evaluate_temperature_modes_offline",
    "evaluate_toolret_checkpoint",
    "generate_negation_noul_eval_suite",
    "generate_negation_noul_train_pack",
    "rank_candidates_bm25_fts5",
    "register_step_one_baselines_and_turn1",
    "register_wave2_experiment",
    "register_wave3_experiment",
    "run_mine_and_rescore",
    "run_wave2_superpack_build",
    "run_wave3_synth_build",
    "run_when2call_turn_build",
    "score_ranking_suite",
]
