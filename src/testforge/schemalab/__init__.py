"""Closed-loop synthetic data lab: Schema Factory, Novelty Gate, Rao-Blackwell Marginalizer, Counterfactuals & Calibration Flywheel."""

from testforge.schemalab.engine import (
    CalibrationFailure,
    CalibrationFlywheel,
    RaoBlackwellMarginalizer,
    SchemaLabEngine,
    run_smoke_test,
    split_by_family,
)
from testforge.schemalab.novelty import SchemaNoveltyGate, hashed_bow_embed
from testforge.schemalab.teachers import (
    CompletionResult,
    LogprobTeacher,
    MockLogprobTeacher,
    OpenAILogprobTeacher,
    TokenLogprobEntry,
)

__all__ = [
    "hashed_bow_embed",
    "SchemaNoveltyGate",
    "TokenLogprobEntry",
    "CompletionResult",
    "LogprobTeacher",
    "OpenAILogprobTeacher",
    "MockLogprobTeacher",
    "RaoBlackwellMarginalizer",
    "SchemaLabEngine",
    "CalibrationFailure",
    "CalibrationFlywheel",
    "split_by_family",
    "run_smoke_test",
]
