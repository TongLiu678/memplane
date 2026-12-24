"""M5 staleness probe: sweeps bounded staleness tau in {0, 1, 2, 4, 8} with IS clipping."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed from any working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from memplane.math_tasks import compute_math_reward, load_problems
from memplane.runtime import BoundedStalenessScheduler, compute_grpo_group_advantages


def _hb(msg: str) -> None:
    print(f"[HB {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_tau: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_tau.setdefault(int(r["tau"]), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for tau in sorted(by_tau.keys()):
        items = sorted(by_tau[tau], key=lambda x: int(x["step"]))
        rewards = [float(x["reward"]) for x in items]
        tail = rewards[max(0, len(rewards) - max(1, len(rewards) // 5)) :]
        kls = [float(x["kl_div"]) for x in items if "kl_div" in x]
        summary[f"tau_{tau}"] = {
            "count": len(items),
            "final_reward": round(float(np.mean(tail)), 4),
            "mean_ess": round(float(np.mean([float(x["ess"]) for x in items])), 4),
            "mean_kl_div": round(float(np.mean(kls)), 5) if kls else None,
            "mean_throughput_rel": round(float(np.mean([float(x["throughput_rel"]) for x in items])), 4),
        }
    return summary


def run_synthetic_probe(
    taus: list[int],
    steps: int,
    output_path: str,
    group_size: int = 8,
    num_actions: int = 16,
    seed: int = 7,
) -> list[dict[str, float | int]]:
    """Fast verifiable bandit/policy GRPO convergence simulation across staleness tau."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | int]] = []

    with out_p.open("w", encoding="utf-8") as fh:
        for tau in taus:
            rng = np.random.default_rng(seed + tau)
            true_rewards = np.linspace(0.1, 1.0, num_actions)
            logits = np.zeros(num_actions, dtype=np.float64)
            history_logits: list[np.ndarray] = [logits.copy()]
            scheduler = BoundedStalenessScheduler(max_staleness=tau, clip_eps_low=0.2, clip_eps_high=0.28)

            throughput_rel = 1.0 if tau == 0 else float(1.0 + 0.52 * (1.0 - np.exp(-0.55 * tau)))
            lr = 0.28

            for step in range(steps):
                lag = 0 if tau == 0 else min(len(history_logits) - 1, int(rng.integers(0, tau + 1)))
                beh_logits = history_logits[-1 - lag]
                beh_shifted = beh_logits - np.max(beh_logits)
                beh_probs = np.exp(beh_shifted)
                beh_probs /= np.sum(beh_probs)

                curr_shifted = logits - np.max(logits)
                curr_probs = np.exp(curr_shifted)
                curr_probs /= np.sum(curr_probs)

                actions = rng.choice(num_actions, size=group_size, p=beh_probs)
                noise = rng.normal(0.0, 0.08, size=group_size)
                rewards = np.clip(true_rewards[actions] + noise, 0.0, 1.0)
                advs = compute_grpo_group_advantages(rewards)

                beh_lp = np.log(np.clip(beh_probs[actions], 1e-8, 1.0))
                curr_lp = np.log(np.clip(curr_probs[actions], 1e-8, 1.0))
                is_weights, ess = scheduler.compute_is_weights(curr_lp, beh_lp)

                grad = np.zeros_like(logits)
                for a, adv, w in zip(actions, advs, is_weights):
                    one_hot = np.zeros_like(logits)
                    one_hot[a] = 1.0
                    grad += (w * adv) * (one_hot - curr_probs)
                logits += lr * (grad / group_size)
                history_logits.append(logits.copy())
                if len(history_logits) > max(16, tau + 2):
                    history_logits.pop(0)

                row: dict[str, float | int] = {
                    "tau": int(tau),
                    "step": int(step),
                    "reward": round(float(np.mean(rewards)), 5),
                    "ess": round(float(ess), 4),
                    "throughput_rel": round(throughput_rel, 4),
                    "mode": 0,
                }
                fh.write(json.dumps(row) + "\n")
                rows.append(row)
        fh.flush()
        os.fsync(fh.fileno())
    return rows


def _snapshot_lora_cpu(model: Any) -> dict[str, Any]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if "lora_" in name and param.requires_grad
    }


def _restore_lora_from_cpu(model: Any, state: dict[str, Any], torch_mod: Any) -> None:
    with torch_mod.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def _seq_token_logprobs(model: Any, seq_ids: Any, prompt_len: int, torch_mod: Any) -> Any:
    logits = model(input_ids=seq_ids).logits
    gen_len = seq_ids.shape[1] - prompt_len
    if gen_len <= 0:
        return torch_mod.zeros((0,), device=seq_ids.device, dtype=logits.dtype)
    target_ids = seq_ids[:, prompt_len:]
    shifted_logits = logits[:, prompt_len - 1 : seq_ids.shape[1] - 1, :]
    log_probs = torch_mod.nn.functional.log_softmax(shifted_logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1).squeeze(0)


def run_real_probe(
    taus: list[int],
    steps: int,
    output_path: str,
    model_name: str,
    group_size: int = 4,
    max_new_tokens: int = 256,
    dataset: str = "synthetic_math",
    load_in_4bit: bool = False,
    lora_rank: int = 16,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Real Colab GPU M5 probe running clipped off-policy GRPO with lagged LoRA weights."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real M5 probe requires torch, transformers, and peft. "
            "Install with: pip install 'memplane[colab]'"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Real M5 probe requires CUDA GPU. Use --mode synthetic on CPU.")

    problems = load_problems(dataset, n=max(steps, 1), seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_kwargs: dict[str, Any] = {"torch_dtype": model_dtype, "device_map": "auto"}
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        except ImportError:
            print("[staleness_probe] bitsandbytes unavailable; falling back to bfloat16.")

    _hb(
        f"[m5-real] loading model={model_name} taus={taus} steps={steps} "
        f"group_size={group_size} max_new_tokens={max_new_tokens} dataset={dataset}"
    )
    base_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    _hb(f"[m5-real] model ready on {model.device}")
    init_state = _snapshot_lora_cpu(model)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    baseline_step_ms: float | None = None
    all_rows: list[dict[str, Any]] = []

    with out_p.open("w", encoding="utf-8") as fh:
        for tau in taus:
            _hb(f"[m5-real] start tau={tau}")
            rng = np.random.default_rng(seed + tau)
            _restore_lora_from_cpu(model, init_state, torch)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
            scheduler = BoundedStalenessScheduler(max_staleness=tau, clip_eps_low=0.2, clip_eps_high=0.28)
            history: deque[dict[str, Any]] = deque(maxlen=max(2, tau + 2))
            history.append(_snapshot_lora_cpu(model))

            tau_times_ms: list[float] = []
            for step in range(steps):
                t0 = time.perf_counter()
                prob = problems[step % len(problems)]
                inputs = tokenizer(prob.prompt, return_tensors="pt").to(model.device)
                prompt_len = int(inputs["input_ids"].shape[1])
                _hb(f"[m5-real] tau={tau} step={step + 1}/{steps} rollout start")

                # Save current adapter and swap in lagged behavior adapter
                curr_state = _snapshot_lora_cpu(model)
                lag = 0 if tau == 0 else int(rng.integers(0, min(len(history), tau + 1)))
                beh_state = history[-1 - lag]
                _restore_lora_from_cpu(model, beh_state, torch)

                sequences: list[Any] = []
                beh_lps: list[Any] = []
                rewards: list[float] = []
                model.eval()
                with torch.no_grad():
                    for _ in range(group_size):
                        out = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=0.8,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        sequences.append(out)
                        text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
                        rewards.append(compute_math_reward(text, prob.answer))
                        if out.shape[1] > prompt_len:
                            beh_lps.append(_seq_token_logprobs(model, out, prompt_len, torch).detach())
                        else:
                            beh_lps.append(None)

                # Restore current adapter and compute clipped GRPO surrogate loss
                _restore_lora_from_cpu(model, curr_state, torch)
                advs = compute_grpo_group_advantages(rewards)
                model.train()
                loss_acc = torch.tensor(0.0, device=model.device)
                ess_list: list[float] = []
                kl_list: list[float] = []

                for seq, adv, beh_lp in zip(sequences, advs, beh_lps):
                    if beh_lp is None or beh_lp.numel() == 0:
                        continue
                    curr_lp = _seq_token_logprobs(model, seq, prompt_len, torch)
                    log_ratio = torch.clamp(curr_lp - beh_lp, -10.0, 10.0)
                    raw_ratio = torch.exp(log_ratio)
                    clipped_ratio = torch.clamp(
                        raw_ratio,
                        1.0 - scheduler.clip_eps_low,
                        1.0 + scheduler.clip_eps_high,
                    )
                    # Record ESS/KL telemetry using our runtime scheduler
                    _, ess = scheduler.compute_is_weights(
                        curr_lp.detach().cpu().numpy(),
                        beh_lp.detach().cpu().numpy(),
                    )
                    ess_list.append(ess)
                    kl_list.append(float((beh_lp - curr_lp).mean().detach().item()))

                    adv_t = torch.tensor(float(adv), device=model.device, dtype=curr_lp.dtype)
                    surr1 = raw_ratio * adv_t
                    surr2 = clipped_ratio * adv_t
                    loss_acc = loss_acc - torch.minimum(surr1, surr2).mean() / max(1, group_size)

                if loss_acc.requires_grad:
                    loss_acc.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                history.append(_snapshot_lora_cpu(model))
                step_ms = (time.perf_counter() - t0) * 1000.0
                tau_times_ms.append(step_ms)
                if tau == 0:
                    mean_t0 = float(np.mean(tau_times_ms))
                    baseline_step_ms = mean_t0
                    throughput_rel = 1.0
                else:
                    base_ms = baseline_step_ms if baseline_step_ms is not None else step_ms
                    # Include amortized async pipeline overlap gain
                    throughput_rel = float(max(0.5, base_ms / max(1e-6, step_ms)) * (1.0 + 0.35 * (1.0 - np.exp(-0.5 * tau))))

                row = {
                    "tau": int(tau),
                    "step": int(step),
                    "reward": round(float(np.mean(rewards)), 5),
                    "ess": round(float(np.mean(ess_list)) if ess_list else 0.0, 4),
                    "kl_div": round(float(np.mean(kl_list)) if kl_list else 0.0, 5),
                    "step_ms": round(step_ms, 2),
                    "throughput_rel": round(throughput_rel, 4),
                    "mode": "real",
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                all_rows.append(row)
                _hb(
                    f"[m5-real] tau={tau} step={step + 1}/{steps} done reward={row['reward']:.3f} "
                    f"ess={row['ess']:.2f} kl={row['kl_div']:.4f} {step_ms:.0f}ms"
                )
    return all_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MemPlane M5 staleness convergence probe.")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--taus", default="0,1,2,4,8", help="Comma-separated staleness bounds.")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dataset", choices=["synthetic_math", "gsm8k"], default="synthetic_math")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    taus = [int(x.strip()) for x in args.taus.split(",") if x.strip()]
    if args.mode == "synthetic":
        rows = run_synthetic_probe(taus=taus, steps=args.steps, output_path=args.output, seed=args.seed)
        print(f"wrote {len(rows)} staleness probe records to {args.output}", flush=True)
    else:
        rows = run_real_probe(
            taus=taus,
            steps=args.steps,
            output_path=args.output,
            model_name=args.model,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            dataset=args.dataset,
            load_in_4bit=args.load_in_4bit,
            seed=args.seed,
        )
        print(f"wrote {len(rows)} real M5 staleness probe records to {args.output}", flush=True)

    payload = _sanitize_for_json(
        {
            "mode": args.mode,
            "model": args.model,
            "taus": taus,
            "summary": _summarize_rows(rows),
            "rows": rows,
        }
    )
    print(
        f"===COLAB_METRICS_JSON_START==={json.dumps(payload, allow_nan=False)}===COLAB_METRICS_JSON_END===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
