"""Verifiable math task generator, optional GSM8K loader, and exact-match reward scoring."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class MathProblem:
    """Single verifiable math reasoning problem with exact numeric answer."""

    prompt: str
    answer: float
    category: str


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _clean_number_str(raw: str) -> str:
    return raw.strip().replace(",", "").replace("$", "").strip()


def extract_numeric_answer(text: str) -> float | None:
    """Extract numeric answer from model output (\\boxed{}, ####, or final number fallback)."""
    if not text:
        return None

    boxed = _BOXED_RE.findall(text)
    if boxed:
        inner = _clean_number_str(boxed[-1])
        m = _NUM_RE.search(inner)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                pass

    hashed = _HASH_RE.findall(text)
    if hashed:
        try:
            return float(_clean_number_str(hashed[-1]))
        except ValueError:
            pass

    nums = _NUM_RE.findall(text)
    if nums:
        try:
            return float(_clean_number_str(nums[-1]))
        except ValueError:
            return None
    return None


def compute_math_reward(response: str, ground_truth: float, tol: float = 1e-3) -> float:
    """Score a model response: 1.0 exact match, 0.1 valid \\boxed{} format bonus, else 0.0."""
    has_boxed = bool(_BOXED_RE.search(response))
    pred = extract_numeric_answer(response)
    if pred is not None and math.isfinite(pred) and abs(pred - ground_truth) <= tol:
        return 1.0
    if has_boxed:
        return 0.1
    return 0.0


def generate_math_problems(n: int, seed: int = 42) -> list[MathProblem]:
    """Deterministically generate n multi-step verifiable math problems."""
    rng = random.Random(seed)
    problems: list[MathProblem] = []
    suffix = " Show your reasoning step by step and put your final numeric answer in \\boxed{}."

    for idx in range(n):
        kind = idx % 3
        if kind == 0:
            # Multi-step arithmetic word problem
            a = rng.randint(12, 48)
            b = rng.randint(3, 15)
            c = rng.randint(5, 30)
            d = rng.randint(2, 6)
            ans = (a * b + c) * d
            prompt = (
                f"A warehouse packs {a} boxes with {b} items each, adds {c} spare items, "
                f"and repeats this identical shipment across {d} days. "
                f"How many items are shipped in total?{suffix}"
            )
            problems.append(MathProblem(prompt=prompt, answer=float(ans), category="arithmetic"))
        elif kind == 1:
            # Linear equation solve for x
            x = rng.randint(3, 29)
            m = rng.randint(2, 11)
            k = rng.randint(4, 35)
            rhs = m * x + k
            prompt = f"Solve for x: {m}x + {k} = {rhs}.{suffix}"
            problems.append(MathProblem(prompt=prompt, answer=float(x), category="linear_eq"))
        else:
            # Rectangle area/perimeter reasoning
            w = rng.randint(4, 20)
            h = rng.randint(w + 1, w + 18)
            perimeter = 2 * (w + h)
            area = w * h
            prompt = (
                f"A rectangle has perimeter {perimeter} and width {w}. "
                f"What is its area?{suffix}"
            )
            problems.append(MathProblem(prompt=prompt, answer=float(area), category="geometry"))

    return problems


def load_gsm8k_problems(n: int, split: str = "train", seed: int = 42) -> list[MathProblem]:
    """Load GSM8K via HuggingFace datasets, falling back to synthetic math if unavailable."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[math_tasks] 'datasets' package not installed; falling back to synthetic_math problems."
        )
        return generate_math_problems(n, seed=seed)

    try:
        ds = load_dataset("openai/gsm8k", "main", split=split)
        suffix = " Show your reasoning step by step and put your final numeric answer in \\boxed{}."
        problems: list[MathProblem] = []
        indices = list(range(len(ds)))
        random.Random(seed).shuffle(indices)
        for i in indices:
            if len(problems) >= n:
                break
            row = ds[i]
            gt = extract_numeric_answer(str(row["answer"]))
            if gt is None:
                continue
            problems.append(
                MathProblem(
                    prompt=f"{row['question']}{suffix}",
                    answer=gt,
                    category="gsm8k",
                )
            )
        if not problems:
            raise ValueError("No valid GSM8K problems parsed.")
        return problems
    except Exception as exc:
        print(
            f"[math_tasks] Could not load GSM8K ({exc}); falling back to synthetic_math problems."
        )
        return generate_math_problems(n, seed=seed)


def load_problems(dataset: str, n: int, seed: int = 42) -> list[MathProblem]:
    """Dispatch helper supporting 'synthetic_math' and 'gsm8k'."""
    if dataset == "gsm8k":
        return load_gsm8k_problems(n, split="train", seed=seed)
    if dataset == "synthetic_math":
        return generate_math_problems(n, seed=seed)
    raise ValueError(f"Unknown dataset: {dataset!r}. Expected 'synthetic_math' or 'gsm8k'.")
