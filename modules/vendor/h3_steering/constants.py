"""Constants of the post-refiner steering maths, at the values upstream sets."""

from __future__ import annotations

POST_REFINER_DIM: int = 5376

NORM_SHIFT_WINDOW: tuple[float, float] = (50.0, 85.0)
NORM_MATCHED_TARGET: float = 67.5

STACK_SHIFT_WARN_NORM: float = NORM_MATCHED_TARGET * 1.45
STACK_SMOOTH_KNEE_NORM: float = 95.5
STACK_SMOOTH_CEIL_NORM: float = 98.5

ERASURE_MAX_RANK: int = 8
ERASURE_RIDGE_REL: float = 0.15
ERASURE_MATCH_TAU: float = 0.15

APPLY_MODES: tuple[str, ...] = (
    "add",
    "add_norm_matched",
    "add_norm_matched_erasure",
    "hold",
    "project_out",
    "amplify",
)
SCALE_MODES: tuple[str, ...] = ("raw", "norm_matched")
