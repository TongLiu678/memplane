"""Backward-compatible re-export wrapper for memplane.math_tasks."""

from memplane.math_tasks import (
    MathProblem,
    compute_math_reward,
    extract_numeric_answer,
    generate_math_problems,
    load_gsm8k_problems,
    load_problems,
)

__all__ = [
    "MathProblem",
    "compute_math_reward",
    "extract_numeric_answer",
    "generate_math_problems",
    "load_gsm8k_problems",
    "load_problems",
]
