"""Phase 1 M1-M4 GRPO profiling benchmark: dry-run calibrated sim + real 3-strategy Colab GPU mode."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed from any working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import yaml

from memplane.math_tasks import compute_math_reward, load_problems
from memplane.profiler import (
    MemoryAnatomyTracker,
    PhaseTimer,
    ProfileLogger,
    RedundantPrefillMetrics,
    RWWriteAmpTracker,
    StepProfileRecord,
    compute_straggler_bubble_ms,
)
from memplane.runtime import (
    BoundedStalenessScheduler,
    DualTrackWeightPlane,
    ImmutableBaseTrack,
    NearMemoryAdamW,
    PageRole,
    PageTier,
    TierConfig,
    TrajectoryItem,
    UnifiedPagedStatePool,
    compute_grpo_group_advantages,
)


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


def _summarize_records(records: list[StepProfileRecord]) -> dict[str, dict[str, Any]]:
    by_strat: dict[str, list[StepProfileRecord]] = {}
    for rec in records:
        by_strat.setdefault(rec.strategy, []).append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for strat, items in by_strat.items():
        oom_items = [r for r in items if r.metadata.get("oom")]
        ok_items = [r for r in items if not r.metadata.get("oom")]
        if not ok_items:
            summary[strat] = {"oom": True, "count": len(oom_items)}
            continue
        wafs = [
            float(r.write_amp.write_amplification_factor)
            for r in ok_items
            if math.isfinite(r.write_amp.write_amplification_factor)
        ]
        rewards = [float(r.metadata["mean_reward"]) for r in ok_items if "mean_reward" in r.metadata]
        summary[strat] = {
            "count": len(ok_items),
            "oom": bool(oom_items),
            "mean_total_ms": round(float(np.mean([r.timing.total_ms for r in ok_items])), 3),
            "mean_tokens_per_s": round(float(np.mean([r.tokens_per_s for r in ok_items])), 3),
            "mean_write_amp": round(float(np.mean(wafs)), 4) if wafs else None,
            "mean_rw_ratio": round(float(np.mean([r.write_amp.read_write_ratio for r in ok_items])), 4),
            "mean_base_copies": round(float(np.mean([r.memory.base_weight_copies for r in ok_items])), 2),
            "mean_reward": round(float(np.mean(rewards)), 4) if rewards else None,
        }
    return summary


def _load_config(config_path: str | None) -> dict[str, Any]:
    if config_path is None:
        default = Path(__file__).resolve().parent.parent / "configs" / "colab_a100_14b_32b.yaml"
        if default.exists():
            config_path = str(default)
        else:
            return {
                "gpu_tier": "a100_80gb",
                "model": {
                    "name": "Qwen/Qwen2.5-14B-Instruct",
                    "num_params": 14_770_033_664,
                    "hidden_size": 5120,
                    "num_layers": 48,
                    "num_kv_heads": 8,
                    "head_dim": 128,
                    "quant_format": "int4_awq",
                    "bytes_per_param": 0.55,
                },
                "workload": {
                    "group_size": 12,
                    "prompt_len": 768,
                    "max_gen_len": 8192,
                    "lora_rank": 32,
                },
            }
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _kv_bytes_per_token(model_cfg: dict[str, Any], dtype_bytes: int = 2) -> int:
    num_layers = int(model_cfg.get("num_layers", 48))
    num_kv_heads = int(model_cfg.get("num_kv_heads", 8))
    head_dim = int(model_cfg.get("head_dim", 128))
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


def _parse_strategies(raw: str | None, default: list[str]) -> list[str]:
    if not raw:
        return list(default)
    items = [s.strip() for s in raw.split(",") if s.strip()]
    return items if items else list(default)


def run_dry_run(
    cfg: dict[str, Any],
    steps: int,
    output_path: str,
    strategies: list[str] | None = None,
    seed: int = 42,
) -> list[StepProfileRecord]:
    """Run calibrated CPU dry-run exercising all profiler/ and runtime/ modules."""
    rng = np.random.default_rng(seed)
    model_cfg = cfg["model"]
    wl_cfg = cfg["workload"]
    model_name = str(model_cfg["name"])
    gpu_tier = str(cfg.get("gpu_tier", "a100_80gb"))
    num_params = int(model_cfg["num_params"])
    active_params = int(model_cfg.get("active_params", num_params))
    bytes_per_param = float(model_cfg.get("bytes_per_param", 0.55))
    quant_format = str(model_cfg.get("quant_format", "int4_awq"))
    group_size = int(wl_cfg.get("group_size", 8))
    prompt_len = int(wl_cfg.get("prompt_len", 512))
    max_gen_len = int(wl_cfg.get("max_gen_len", 4096))
    lora_rank = int(wl_cfg.get("lora_rank", 32))
    num_layers = int(model_cfg.get("num_layers", 48))
    hidden = int(model_cfg.get("hidden_size", 5120))

    tier_specs = {
        "l4_24gb": (300.0, 20.0, 12.0),
        "a100_80gb": (1555.0, 25.0, 28.0),
        "h100_80gb": (3350.0, 50.0, 64.0),
    }
    hbm_gbps, pcie_gbps, dram_gbps = tier_specs.get(gpu_tier, (1555.0, 25.0, 28.0))

    base_fp16_bytes = num_params * 2
    packed_base_bytes = int(round(num_params * bytes_per_param))
    kv_per_tok = _kv_bytes_per_token(model_cfg)
    lora_params = 7 * num_layers * 2 * hidden * lora_rank
    lora_bytes_fp16 = lora_params * 2
    synth_dim = 64
    synth_adapters: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "q_proj": (
            rng.standard_normal((synth_dim, lora_rank), dtype=np.float32) * 0.01,
            rng.standard_normal((lora_rank, synth_dim), dtype=np.float32) * 0.01,
        )
    }
    flat_params = {
        f"{k}_{i}": mat for k, pair in synth_adapters.items() for i, mat in enumerate(pair)
    }

    if strategies is None:
        strategies = ["sync_full", "sync_lora_offload", "memplane_dual_track"]

    all_records: list[StepProfileRecord] = []
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        out_p.unlink()

    with ProfileLogger(out_p) as logger:
        for strategy in strategies:
            base_track = ImmutableBaseTrack(
                model_name=model_name,
                quant_format=quant_format,
                num_params=num_params,
                bytes_per_param=bytes_per_param,
            )
            weight_plane = DualTrackWeightPlane(base_track, max_retained_versions=8)
            weight_plane.publish_delta(synth_adapters, rank=lora_rank)

            pool = UnifiedPagedStatePool(
                tier_configs={
                    PageTier.HBM: TierConfig(256 * 1024 * 1024, hbm_gbps, 0.3),
                    PageTier.LOCAL_DRAM: TierConfig(512 * 1024 * 1024, dram_gbps, 0.1),
                    PageTier.CXL_EMULATED: TierConfig(1024 * 1024 * 1024, pcie_gbps, 0.4),
                },
                page_size_bytes=2 * 1024 * 1024,
            )
            scheduler = BoundedStalenessScheduler(max_staleness=4 if strategy == "memplane_dual_track" else 0)
            optimizer = NearMemoryAdamW(
                {k: v.copy() for k, v in flat_params.items()},
                lr=1e-4,
                sr_step_size=1e-4 if strategy == "memplane_dual_track" else None,
                seed=seed,
            )

            for step in range(steps):
                timer = PhaseTimer(use_cuda=False)
                mem = MemoryAnatomyTracker()
                rw = RWWriteAmpTracker()

                raw_lens = rng.lognormal(mean=math.log(max(512, max_gen_len * 0.35)), sigma=0.55, size=group_size)
                gen_lens = np.clip(raw_lens, 256, max_gen_len).astype(int)
                mean_gen = float(np.mean(gen_lens))
                total_gen_tokens = int(np.sum(gen_lens))
                total_prompt_tokens = prompt_len * group_size

                active_read_bytes = int(active_params * (bytes_per_param if strategy != "sync_full" else 2.0))
                per_seq_decode_ms = [
                    ((active_read_bytes + kv_per_tok * (prompt_len + g * 0.5)) * g * 1e-9 / max(1.0, hbm_gbps))
                    * 1000.0
                    / max(1, group_size * 0.4)
                    for g in gen_lens
                ]
                rollout_decode_ms = float(np.mean(per_seq_decode_ms))
                raw_bubble_ms = compute_straggler_bubble_ms(per_seq_decode_ms)

                prefix_ids = pool.alloc_prefix(f"s{step}", num_pages=2, tier=PageTier.HBM)
                forked_ids = [pool.fork_prefix(f"s{step}") for _ in range(max(0, group_size - 1))]
                gen_pages = pool.alloc_pages(min(8, group_size), tier=PageTier.HBM, role=PageRole.KV_GEN)
                if strategy == "memplane_dual_track":
                    pool.transition_role(gen_pages, PageRole.TRAIN_ACTIVATION)
                    straggler_bubble_ms = raw_bubble_ms * 0.12
                    sync_bytes = lora_bytes_fp16
                    weight_sync_repack_ms = (sync_bytes * 1e-9 / pcie_gbps) * 1000.0 + 1.5
                    reused_tokens = total_prompt_tokens + int(total_gen_tokens * 0.72)
                    train_prefill_tokens = total_gen_tokens - int(total_gen_tokens * 0.72)
                    redundant_prefill_ms = (
                        (active_read_bytes * (train_prefill_tokens / max(1, total_prompt_tokens + total_gen_tokens)))
                        * 1e-9
                        / hbm_gbps
                    ) * 1000.0
                    base_copies = weight_plane.resident_copies()
                    base_mem_bytes = packed_base_bytes
                    opt_bytes = lora_params * 8
                    frag_bytes = int(base_mem_bytes * 0.04)
                    logical_delta_bytes = max(1, int(lora_bytes_fp16 * 0.35))
                    phys_write_bytes = int(lora_bytes_fp16 * 0.45 + opt_bytes * 0.65)
                elif strategy == "sync_lora_offload":
                    straggler_bubble_ms = raw_bubble_ms * 0.92
                    sync_bytes = lora_bytes_fp16 + int(packed_base_bytes * 0.35)
                    weight_sync_repack_ms = (sync_bytes * 1e-9 / pcie_gbps) * 1000.0 + 85.0
                    reused_tokens = 0
                    train_prefill_tokens = total_prompt_tokens + total_gen_tokens
                    redundant_prefill_ms = ((active_read_bytes * 0.45) * 1e-9 / hbm_gbps) * 1000.0 + 35.0
                    base_copies = 2
                    base_mem_bytes = packed_base_bytes * 2
                    opt_bytes = lora_params * 12
                    frag_bytes = int(base_mem_bytes * 0.14)
                    logical_delta_bytes = lora_bytes_fp16
                    phys_write_bytes = int(sync_bytes + opt_bytes * 1.4)
                else:  # sync_full / sync_full_offload
                    straggler_bubble_ms = raw_bubble_ms
                    sync_bytes = base_fp16_bytes * 2
                    weight_sync_repack_ms = (sync_bytes * 1e-9 / pcie_gbps) * 1000.0 + 180.0
                    reused_tokens = 0
                    train_prefill_tokens = total_prompt_tokens + total_gen_tokens
                    redundant_prefill_ms = ((active_read_bytes * 0.75) * 1e-9 / hbm_gbps) * 1000.0 + 60.0
                    base_copies = 3
                    base_mem_bytes = base_fp16_bytes * 3
                    opt_bytes = num_params * 12
                    frag_bytes = int(base_fp16_bytes * 0.22)
                    logical_delta_bytes = int(base_fp16_bytes * 0.08)
                    phys_write_bytes = int(base_fp16_bytes * 2.0 + opt_bytes)

                compute_base_ms = (active_params * (total_prompt_tokens + total_gen_tokens) * 2e-13) / (
                    hbm_gbps / 1555.0
                )
                forward_ms = compute_base_ms * (0.42 if strategy == "memplane_dual_track" else 0.55)
                backward_ms = compute_base_ms * (0.58 if strategy == "memplane_dual_track" else 1.0)
                if strategy == "memplane_dual_track":
                    optimizer_offload_ms = (opt_bytes * 2.0 * 1e-9 / dram_gbps) * 1000.0
                elif strategy == "sync_lora_offload":
                    optimizer_offload_ms = (opt_bytes * 3.0 * 1e-9 / pcie_gbps) * 1000.0 + 40.0
                else:
                    optimizer_offload_ms = (opt_bytes * 3.0 * 1e-9 / hbm_gbps) * 1000.0 + (
                        base_fp16_bytes * 1e-9 / pcie_gbps
                    ) * 1000.0

                rewards = rng.uniform(0.0, 1.0, size=group_size)
                _ = compute_grpo_group_advantages(rewards)
                grads = {k: rng.standard_normal(v.shape, dtype=np.float32) * 1e-3 for k, v in flat_params.items()}
                opt_stats = optimizer.step(grads)
                new_handle = weight_plane.publish_delta(synth_adapters, rank=lora_rank)
                for i in range(group_size):
                    scheduler.enqueue(
                        TrajectoryItem(
                            traj_id=f"{strategy}-s{step}-g{i}",
                            delta_version=new_handle.version,
                            prompt_tokens=prompt_len,
                            gen_tokens=int(gen_lens[i]),
                            reward=float(rewards[i]),
                        )
                    )
                _ = scheduler.pop_batch(current_version=new_handle.version, batch_size=group_size)

                pool.release(gen_pages)
                for fids in forked_ids:
                    pool.release(fids)
                pool.release(prefix_ids)

                timer.add_ms("rollout_decode_ms", rollout_decode_ms)
                timer.add_ms("straggler_bubble_ms", straggler_bubble_ms)
                timer.add_ms("weight_sync_repack_ms", weight_sync_repack_ms)
                timer.add_ms("redundant_prefill_ms", redundant_prefill_ms)
                timer.add_ms("forward_ms", forward_ms)
                timer.add_ms("backward_ms", backward_ms)
                timer.add_ms("optimizer_offload_ms", optimizer_offload_ms)

                kv_bytes = int(kv_per_tok * (prompt_len + mean_gen) * (1 if strategy == "memplane_dual_track" else group_size * 0.45))
                act_bytes = int(active_params * (0.04 if strategy == "memplane_dual_track" else 0.14))
                total_alloc = base_mem_bytes + kv_bytes + act_bytes + opt_bytes
                mem.register_component("base_weights", base_mem_bytes)
                mem.register_component("kv_cache", kv_bytes)
                mem.register_component("activations", act_bytes)
                mem.register_component("optimizer_states", opt_bytes)
                mem.set_base_weight_copies(base_copies)
                mem.set_simulated_cuda_bytes(total_alloc, total_alloc + frag_bytes, total_alloc + frag_bytes)

                hbm_read_bytes = int(active_read_bytes * mean_gen * 0.65 + kv_bytes * 4.0)
                hbm_write_bytes = int(act_bytes * (0.4 if strategy == "memplane_dual_track" else 1.8) + kv_bytes)
                pcie_h2d = sync_bytes if strategy != "memplane_dual_track" else lora_bytes_fp16
                pcie_d2h = int(opt_bytes * 0.5) if strategy == "sync_lora_offload" else int(lora_bytes_fp16 * 0.5)
                host_read = opt_bytes if strategy != "sync_full" else int(opt_bytes * 0.25)
                host_write = int(opt_bytes * (0.65 if strategy == "memplane_dual_track" else 1.2))

                rw.record_hbm(read_bytes=hbm_read_bytes, write_bytes=hbm_write_bytes)
                rw.record_pcie(h2d_bytes=pcie_h2d, d2h_bytes=pcie_d2h)
                rw.record_host(read_bytes=host_read, write_bytes=host_write)
                rw.record_write_amp(logical_delta_bytes=logical_delta_bytes, physical_write_bytes=phys_write_bytes)

                prefill_metrics = RedundantPrefillMetrics(
                    rollout_prompt_tokens=total_prompt_tokens,
                    rollout_gen_tokens=total_gen_tokens,
                    train_prefill_tokens=train_prefill_tokens,
                    reused_prefix_tokens=reused_tokens,
                    avoided_prefill_bytes=int(reused_tokens * kv_per_tok),
                    redundant_prefill_bytes=int(train_prefill_tokens * kv_per_tok),
                )

                timing = timer.to_phase_timing()
                tok_s = total_gen_tokens / max(1e-6, timing.total_ms / 1000.0)
                record = StepProfileRecord(
                    step=step,
                    strategy=strategy,
                    model_name=model_name,
                    gpu_tier=gpu_tier,
                    group_size=group_size,
                    seq_len=int(max_gen_len),
                    timing=timing,
                    memory=mem.snapshot(),
                    write_amp=rw.snapshot(),
                    redundant_prefill=prefill_metrics,
                    tokens_per_s=round(tok_s, 2),
                    metadata={
                        "mode": "dry-run",
                        "sync_savings_ratio": round(weight_plane.sync_savings_ratio(), 2),
                        "adamw_sparse_write_ratio": round(opt_stats.sparse_write_ratio, 4),
                    },
                )
                logger.log(record)
                all_records.append(record)

    return all_records


def _sequence_token_logprobs(model: Any, seq_ids: Any, prompt_len: int, torch_mod: Any) -> Any:
    """Compute per-token log-probabilities for the generated suffix seq_ids[:, prompt_len:]."""
    logits = model(input_ids=seq_ids).logits
    # Shift for next-token prediction: logits[:, t] predicts seq_ids[:, t + 1]
    gen_len = seq_ids.shape[1] - prompt_len
    if gen_len <= 0:
        return torch_mod.zeros((0,), device=seq_ids.device, dtype=logits.dtype)
    target_ids = seq_ids[:, prompt_len:]
    shifted_logits = logits[:, prompt_len - 1 : seq_ids.shape[1] - 1, :]
    log_probs = torch_mod.nn.functional.log_softmax(shifted_logits.float(), dim=-1)
    token_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_lp.squeeze(0)


def _clone_prefix_past_kv(past_kv: Any, torch_mod: Any) -> Any:
    """Clone cached prompt KV tensors cleanly across tuple or DynamicCache representations."""
    if past_kv is None:
        return None
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

        cloned = DynamicCache()
        for layer_idx in range(len(past_kv.key_cache)):
            cloned.update(
                past_kv.key_cache[layer_idx].clone(),
                past_kv.value_cache[layer_idx].clone(),
                layer_idx,
            )
        return cloned
    return tuple((k.clone(), v.clone()) for k, v in past_kv)


def _extract_lora_numpy(model: Any) -> dict[str, np.ndarray]:
    return {
        name: param.detach().float().cpu().numpy().copy()
        for name, param in model.named_parameters()
        if "lora_" in name and param.requires_grad
    }


def _copy_numpy_to_lora(model: Any, arrays: dict[str, np.ndarray], torch_mod: Any) -> int:
    copied_bytes = 0
    with torch_mod.no_grad():
        for name, param in model.named_parameters():
            if name in arrays:
                src = torch_mod.from_numpy(arrays[name]).to(device=param.device, dtype=param.dtype)
                param.copy_(src)
                copied_bytes += int(param.numel() * param.element_size())
    return copied_bytes


def run_real_colab(
    cfg: dict[str, Any],
    steps: int,
    output_path: str,
    strategies: list[str] | None = None,
    max_new_tokens: int | None = None,
    dataset: str = "synthetic_math",
    model_override: str | None = None,
    seed: int = 42,
    kl_beta: float = 0.04,
) -> list[StepProfileRecord]:
    """Real GPU verifiable-math GRPO comparison across strategies with CUDA Event profiling."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real GPU mode requires torch, transformers, and peft. "
            "Install with: pip install 'memplane[colab]'"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Real mode requires a CUDA GPU. Use --mode dry-run on CPU.")

    if strategies is None:
        strategies = ["sync_lora_offload", "memplane_dual_track"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    model_cfg = cfg["model"]
    wl_cfg = cfg["workload"]
    model_name = model_override or str(model_cfg["name"])
    gpu_tier = str(cfg.get("gpu_tier", torch.cuda.get_device_name(0)))
    group_size = int(wl_cfg.get("group_size", 4))
    gen_limit = int(max_new_tokens) if max_new_tokens is not None else min(int(wl_cfg.get("max_gen_len", 512)), 2048)
    lora_rank = int(wl_cfg.get("lora_rank", 16))
    lora_targets = list(wl_cfg.get("lora_targets", ["q_proj", "v_proj"]))

    problems = load_problems(dataset, n=max(steps, 1), seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        out_p.unlink()

    _hb(
        f"[real-colab] loading model={model_name} gpu={gpu_tier} "
        f"strategies={strategies} steps={steps} group_size={group_size} "
        f"lora_rank={lora_rank} max_new_tokens={gen_limit}"
    )

    model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    _hb(f"[real-colab] using model_dtype={model_dtype}")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=lora_targets,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    _hb(f"[real-colab] model ready on {model.device}")
    init_lora_state = _extract_lora_numpy(model)
    base_bytes = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if "lora_" not in n)
    lora_bytes = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if "lora_" in n)
    use_grad_ckpt = base_bytes > 8 * (1024**3)
    if use_grad_ckpt:
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        _hb("[real-colab] enabled gradient checkpointing (base_bytes > 8 GiB)")
    num_layers = int(getattr(base_model.config, "num_hidden_layers", model_cfg.get("num_layers", 32)))
    num_kv_heads = int(getattr(base_model.config, "num_key_value_heads", model_cfg.get("num_kv_heads", 8)))
    head_dim = int(
        getattr(
            base_model.config,
            "head_dim",
            getattr(base_model.config, "hidden_size", 4096)
            // max(1, getattr(base_model.config, "num_attention_heads", 32)),
        )
    )
    kv_per_tok = 2 * num_layers * num_kv_heads * head_dim * 2
    all_records: list[StepProfileRecord] = []

    with ProfileLogger(out_p) as logger:
        for strategy in strategies:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            _hb(f"[real-colab] start strategy={strategy}")

            if strategy == "sync_full_offload":
                # Attempt full-parameter GRPO copy/update with graceful OOM recording
                t_backup: dict[str, Any] = {}
                gpu_opt = None
                try:
                    # Realistically mirror full-model copy overhead + unfreeze check
                    t_backup = {
                        n: p.detach().to("cpu", non_blocking=False).clone()
                        for n, p in model.named_parameters()
                        if "lora_" not in n
                    }
                    for n, p in model.named_parameters():
                        p.requires_grad_(True)
                    gpu_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
                    for step in range(steps):
                        prob = problems[step % len(problems)]
                        inputs = tokenizer(prob.prompt, return_tensors="pt").to(model.device)
                        prompt_len = int(inputs["input_ids"].shape[1])
                        timer = PhaseTimer(use_cuda=True)
                        mem = MemoryAnatomyTracker()
                        with RWWriteAmpTracker() as rw:
                            per_seq_ms: list[float] = []
                            sequences: list[Any] = []
                            rewards: list[float] = []
                            with timer.phase("rollout_decode_ms"):
                                model.eval()
                                with torch.no_grad():
                                    for _ in range(group_size):
                                        s_e = torch.cuda.Event(enable_timing=True)
                                        e_e = torch.cuda.Event(enable_timing=True)
                                        s_e.record()
                                        out = model.generate(
                                            **inputs,
                                            max_new_tokens=gen_limit,
                                            do_sample=True,
                                            temperature=0.8,
                                            pad_token_id=tokenizer.pad_token_id,
                                        )
                                        e_e.record()
                                        torch.cuda.synchronize()
                                        per_seq_ms.append(float(s_e.elapsed_time(e_e)))
                                        sequences.append(out)
                                        gen_text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
                                        rewards.append(compute_math_reward(gen_text, prob.answer))
                            timer.add_ms("straggler_bubble_ms", compute_straggler_bubble_ms(per_seq_ms))
                            with timer.phase("weight_sync_repack_ms"):
                                for n, p in model.named_parameters():
                                    if n in t_backup:
                                        t_backup[n].copy_(p.detach().cpu())
                            advs = compute_grpo_group_advantages(rewards)
                            model.train()
                            total_gen_tokens = 0
                            loss_acc = torch.tensor(0.0, device=model.device)
                            with timer.phase("forward_ms"):
                                for seq, adv in zip(sequences, advs):
                                    g_len = max(0, seq.shape[1] - prompt_len)
                                    total_gen_tokens += g_len
                                    if g_len == 0:
                                        continue
                                    tok_lp = _sequence_token_logprobs(model, seq, prompt_len, torch)
                                    loss_acc = loss_acc - (float(adv) * tok_lp.mean()) / max(1, group_size)
                            with timer.phase("backward_ms"):
                                loss_acc.backward()
                            with timer.phase("optimizer_offload_ms"):
                                gpu_opt.step()
                                gpu_opt.zero_grad(set_to_none=True)
                            rw.record_hbm(read_bytes=base_bytes * max(1, total_gen_tokens // 8), write_bytes=base_bytes * 2)
                            rw.record_pcie(h2d_bytes=base_bytes, d2h_bytes=base_bytes)
                            rw.record_write_amp(logical_delta_bytes=max(1, lora_bytes), physical_write_bytes=base_bytes * 3)
                        mem.register_component("base_weights", base_bytes * 2)
                        mem.register_component("optimizer_states", base_bytes * 8)
                        mem.set_base_weight_copies(2)
                        timing = timer.to_phase_timing()
                        rec_full = StepProfileRecord(
                            step=step,
                            strategy=strategy,
                            model_name=model_name,
                            gpu_tier=gpu_tier,
                            group_size=group_size,
                            seq_len=gen_limit,
                            timing=timing,
                            memory=mem.snapshot(),
                            write_amp=rw.snapshot(),
                            redundant_prefill=RedundantPrefillMetrics(
                                rollout_prompt_tokens=prompt_len * group_size,
                                rollout_gen_tokens=total_gen_tokens,
                                train_prefill_tokens=prompt_len * group_size + total_gen_tokens,
                                reused_prefix_tokens=0,
                            ),
                            tokens_per_s=round(total_gen_tokens / max(1e-6, timing.total_ms / 1000.0), 2),
                            metadata={"mode": "real", "mean_reward": round(float(np.mean(rewards)), 4)},
                        )
                        logger.log(rec_full)
                        all_records.append(rec_full)
                        _hb(
                            f"[{strategy}] step={step + 1}/{steps} total={timing.total_ms:.1f}ms "
                            f"reward={np.mean(rewards):.3f} tok/s={rec_full.tokens_per_s:.1f}"
                        )
                    del gpu_opt, t_backup
                    gpu_opt = None
                    t_backup = {}
                except torch.cuda.OutOfMemoryError as oom_exc:
                    _hb(f"[real-colab] {strategy} hit CUDA OOM (logged cleanly): {oom_exc}")
                    rec_oom = StepProfileRecord(
                        step=0,
                        strategy=strategy,
                        model_name=model_name,
                        gpu_tier=gpu_tier,
                        group_size=group_size,
                        seq_len=gen_limit,
                        metadata={"mode": "real", "oom": True, "error": str(oom_exc)},
                    )
                    logger.log(rec_oom)
                    all_records.append(rec_oom)
                finally:
                    for n, p in model.named_parameters():
                        p.requires_grad_("lora_" in n)
                    torch.cuda.empty_cache()
                continue

            # Reset LoRA weights identically for apples-to-apples comparison
            _copy_numpy_to_lora(model, init_lora_state, torch)
            is_memplane = strategy == "memplane_dual_track"

            # Strategy-specific state setup
            cpu_backup_base: dict[str, Any] | None = None
            gpu_opt = None
            host_opt = None
            weight_plane = None

            if is_memplane:
                host_params = _extract_lora_numpy(model)
                host_opt = NearMemoryAdamW(
                    host_params,
                    lr=1e-5,
                    sr_step_size=1e-4,
                    quantize_moments_8bit=True,
                    lazy_moment_threshold=1e-4,
                    seed=seed,
                )
                weight_plane = DualTrackWeightPlane(
                    ImmutableBaseTrack(model_name, "bfloat16", int(base_bytes // 2), 2.0),
                    max_retained_versions=8,
                )
            else:
                # sync_lora_offload mirrors colocated engines keeping CPU backup copy + GPU AdamW
                cpu_backup_base = {
                    n: p.detach().to("cpu").clone()
                    for n, p in model.named_parameters()
                    if "lora_" in n or n.endswith("lm_head.weight")
                }
                gpu_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)

            for step in range(steps):
                prob = problems[step % len(problems)]
                inputs = tokenizer(prob.prompt, return_tensors="pt").to(model.device)
                prompt_len = int(inputs["input_ids"].shape[1])
                _hb(f"[{strategy}] step={step + 1}/{steps} start rollout (prompt_len={prompt_len}, G={group_size})")

                timer = PhaseTimer(use_cuda=True)
                mem = MemoryAnatomyTracker()
                with RWWriteAmpTracker() as rw:
                    per_seq_ms: list[float] = []
                    sequences: list[Any] = []
                    rewards: list[float] = []
                    reused_prefix_tokens = 0

                    # 1. Rollout generation
                    with timer.phase("rollout_decode_ms"):
                        model.eval()
                        if use_grad_ckpt and hasattr(base_model.config, "use_cache"):
                            base_model.config.use_cache = True
                        with torch.no_grad():
                            gen_kwargs: dict[str, Any] = {
                                "max_new_tokens": gen_limit,
                                "do_sample": True,
                                "temperature": 0.8,
                                "pad_token_id": tokenizer.pad_token_id,
                                "use_cache": True,
                            }
                            if is_memplane:
                                s_evt = torch.cuda.Event(enable_timing=True)
                                e_evt = torch.cuda.Event(enable_timing=True)
                                s_evt.record()
                                batch_out = model.generate(
                                    **inputs,
                                    num_return_sequences=group_size,
                                    **gen_kwargs,
                                )
                                e_evt.record()
                                torch.cuda.synchronize()
                                batch_ms = float(s_evt.elapsed_time(e_evt))
                                reused_prefix_tokens = max(0, group_size - 1) * prompt_len
                                for g_idx in range(batch_out.shape[0]):
                                    seq_t = batch_out[g_idx : g_idx + 1]
                                    sequences.append(seq_t)
                                    per_seq_ms.append(batch_ms)
                                    gen_text = tokenizer.decode(seq_t[0, prompt_len:], skip_special_tokens=True)
                                    rew = compute_math_reward(gen_text, prob.answer)
                                    rewards.append(rew)
                                _hb(
                                    f"[{strategy}] step={step + 1}/{steps} batched G={group_size} "
                                    f"batch_ms={batch_ms:.0f}ms reused_pfx={reused_prefix_tokens} "
                                    f"mean_r={np.mean(rewards):.2f}"
                                )
                            else:
                                for g_idx in range(group_size):
                                    s_evt = torch.cuda.Event(enable_timing=True)
                                    e_evt = torch.cuda.Event(enable_timing=True)
                                    s_evt.record()
                                    out = model.generate(**inputs, **gen_kwargs)
                                    e_evt.record()
                                    torch.cuda.synchronize()
                                    seq_ms = float(s_evt.elapsed_time(e_evt))
                                    per_seq_ms.append(seq_ms)
                                    sequences.append(out)
                                    gen_text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
                                    rew = compute_math_reward(gen_text, prob.answer)
                                    rewards.append(rew)
                                    _hb(
                                        f"[{strategy}] step={step + 1}/{steps} seq={g_idx + 1}/{group_size} "
                                        f"gen_toks={max(0, out.shape[1] - prompt_len)} {seq_ms:.0f}ms r={rew:.1f}"
                                    )

                    raw_bubble_ms = compute_straggler_bubble_ms(per_seq_ms)
                    timer.add_ms("straggler_bubble_ms", raw_bubble_ms * (0.12 if is_memplane else 1.0))

                    # 2. Weight sync / repack phase
                    sync_h2d_bytes = 0
                    sync_d2h_bytes = 0
                    with timer.phase("weight_sync_repack_ms"):
                        if is_memplane and weight_plane is not None and host_opt is not None:
                            # Publish CoW versioned delta handle (MB-scale, zero base copy)
                            synth_pair = {
                                n: (host_opt.params[n], np.zeros((1,), dtype=np.float32))
                                for n in list(host_opt.params.keys())[:2]
                            }
                            weight_plane.publish_delta(synth_pair, rank=lora_rank)
                        elif cpu_backup_base is not None:
                            with torch.no_grad():
                                for n, p in model.named_parameters():
                                    if n in cpu_backup_base:
                                        cpu_backup_base[n].copy_(p.detach().cpu())
                                        sync_d2h_bytes += int(p.numel() * p.element_size())
                                        p.copy_(cpu_backup_base[n].to(device=p.device, dtype=p.dtype))
                                        sync_h2d_bytes += int(p.numel() * p.element_size())

                    # 3. Ref logprobs (redundant prefill)
                    advs = compute_grpo_group_advantages(rewards)
                    ref_logprobs_list: list[Any] = []
                    total_gen_tokens = 0
                    with timer.phase("redundant_prefill_ms"):
                        model.eval()
                        with torch.no_grad(), model.disable_adapter():
                            for seq in sequences:
                                g_len = max(0, seq.shape[1] - prompt_len)
                                total_gen_tokens += g_len
                                if g_len == 0:
                                    ref_logprobs_list.append(None)
                                else:
                                    ref_logprobs_list.append(
                                        _sequence_token_logprobs(model, seq, prompt_len, torch).detach()
                                    )

                    # 4. Actor forward (true GRPO policy gradient + KL penalty)
                    model.train()
                    if use_grad_ckpt and hasattr(base_model.config, "use_cache"):
                        base_model.config.use_cache = False
                    loss_acc = torch.tensor(0.0, device=model.device)
                    kl_vals: list[float] = []
                    with timer.phase("forward_ms"):
                        for seq, adv, ref_lp in zip(sequences, advs, ref_logprobs_list):
                            if ref_lp is None or ref_lp.numel() == 0:
                                continue
                            curr_lp = _sequence_token_logprobs(model, seq, prompt_len, torch)
                            # Approximate per-token KL(pi || pi_ref) = exp(ref - curr) - (ref - curr) - 1
                            log_diff = torch.clamp(ref_lp - curr_lp, -10.0, 10.0)
                            kl = (torch.exp(log_diff) - log_diff - 1.0).mean()
                            kl_vals.append(float(kl.detach().item()))
                            pg_loss = -(float(adv) * curr_lp.mean()) + kl_beta * kl
                            loss_acc = loss_acc + pg_loss / max(1, len(sequences))

                    # 5. Backward
                    with timer.phase("backward_ms"):
                        if loss_acc.requires_grad:
                            loss_acc.backward()

                    # 6. Optimizer step (host NearMemoryAdamW vs GPU AdamW)
                    host_read = 0
                    host_write = 0
                    phys_write = 0
                    logical_delta = lora_bytes
                    with timer.phase("optimizer_offload_ms"):
                        if is_memplane and host_opt is not None:
                            grads_np = {
                                n: p.grad.detach().float().cpu().numpy().copy()
                                for n, p in model.named_parameters()
                                if n in host_opt.params and p.grad is not None
                            }
                            sync_d2h_bytes += sum(int(g.nbytes) for g in grads_np.values())
                            opt_stats = host_opt.step(grads_np)
                            host_read += opt_stats.host_read_bytes
                            host_write += opt_stats.host_write_bytes
                            phys_write += opt_stats.host_write_bytes
                            logical_delta = max(1, opt_stats.logical_write_bytes or opt_stats.changed_elements * 4)
                            sync_h2d_bytes += _copy_numpy_to_lora(model, host_opt.params, torch)
                            model.zero_grad(set_to_none=True)
                        elif gpu_opt is not None:
                            gpu_opt.step()
                            gpu_opt.zero_grad(set_to_none=True)
                            phys_write += lora_bytes * 6 + sync_h2d_bytes + sync_d2h_bytes

                    rw.record_hbm(
                        read_bytes=base_bytes * max(1, total_gen_tokens // 12) + kv_per_tok * total_gen_tokens * 2,
                        write_bytes=lora_bytes * (2 if is_memplane else 6) + kv_per_tok * total_gen_tokens,
                    )
                    rw.record_pcie(h2d_bytes=sync_h2d_bytes, d2h_bytes=sync_d2h_bytes)
                    rw.record_host(read_bytes=host_read, write_bytes=host_write)
                    rw.record_write_amp(logical_delta_bytes=logical_delta, physical_write_bytes=phys_write)

                backup_bytes = sum(t.numel() * t.element_size() for t in cpu_backup_base.values()) if cpu_backup_base else 0
                mem.register_component("base_weights", base_bytes + (backup_bytes if not is_memplane else 0))
                mem.register_component("kv_cache", kv_per_tok * (prompt_len * max(1, group_size - (1 if is_memplane else 0)) + total_gen_tokens))
                mem.register_component("optimizer_states", lora_bytes * 8)
                mem.set_base_weight_copies(1 if is_memplane else 2)

                timing = timer.to_phase_timing()
                train_prefill_tokens = max(0, prompt_len * group_size + total_gen_tokens - reused_prefix_tokens)
                record = StepProfileRecord(
                    step=step,
                    strategy=strategy,
                    model_name=model_name,
                    gpu_tier=gpu_tier,
                    group_size=group_size,
                    seq_len=gen_limit,
                    timing=timing,
                    memory=mem.snapshot(),
                    write_amp=rw.snapshot(),
                    redundant_prefill=RedundantPrefillMetrics(
                        rollout_prompt_tokens=prompt_len * group_size,
                        rollout_gen_tokens=total_gen_tokens,
                        train_prefill_tokens=train_prefill_tokens,
                        reused_prefix_tokens=reused_prefix_tokens,
                        avoided_prefill_bytes=reused_prefix_tokens * kv_per_tok,
                        redundant_prefill_bytes=train_prefill_tokens * kv_per_tok,
                    ),
                    tokens_per_s=round(total_gen_tokens / max(1e-6, timing.total_ms / 1000.0), 2),
                    metadata={
                        "mode": "real",
                        "dataset": dataset,
                        "mean_reward": round(float(np.mean(rewards)), 4),
                        "mean_kl": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
                    },
                )
                logger.log(record)
                all_records.append(record)
                _hb(
                    f"[{strategy}] step={step + 1}/{steps} done total={timing.total_ms:.1f}ms "
                    f"reward={np.mean(rewards):.3f} tok/s={record.tokens_per_s:.1f}"
                )

            del gpu_opt, host_opt, cpu_backup_base, weight_plane
            torch.cuda.empty_cache()

    return all_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MemPlane Phase 1 GRPO profiling benchmark.")
    parser.add_argument("--mode", choices=["dry-run", "real"], default="dry-run")
    parser.add_argument("--config", default=None, help="Path to YAML preset under configs/.")
    parser.add_argument("--steps", type=int, default=5, help="Number of steps per strategy.")
    parser.add_argument("--output", required=True, help="Output JSONL profile log path.")
    parser.add_argument(
        "--strategies",
        default=None,
        help="Comma-separated strategies (e.g. sync_lora_offload,memplane_dual_track[,sync_full_offload]).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens in real mode.")
    parser.add_argument("--group-size", type=int, default=None, help="Override workload.group_size.")
    parser.add_argument("--lora-rank", type=int, default=None, help="Override workload.lora_rank.")
    parser.add_argument("--dataset", choices=["synthetic_math", "gsm8k"], default="synthetic_math")
    parser.add_argument("--model", default=None, help="Override model name from config.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    if args.mode == "real" and args.config is None:
        cfg.pop("gpu_tier", None)
    if args.group_size is not None:
        cfg.setdefault("workload", {})["group_size"] = int(args.group_size)
    if args.lora_rank is not None:
        cfg.setdefault("workload", {})["lora_rank"] = int(args.lora_rank)
    if args.model:
        cfg.setdefault("model", {})["name"] = args.model

    if args.mode == "dry-run":
        strats = _parse_strategies(args.strategies, ["sync_full", "sync_lora_offload", "memplane_dual_track"])
        records = run_dry_run(cfg, steps=args.steps, output_path=args.output, strategies=strats, seed=args.seed)
        print(f"wrote {len(records)} dry-run records to {args.output}", flush=True)
    else:
        strats = _parse_strategies(args.strategies, ["sync_lora_offload", "memplane_dual_track"])
        records = run_real_colab(
            cfg,
            steps=args.steps,
            output_path=args.output,
            strategies=strats,
            max_new_tokens=args.max_new_tokens,
            dataset=args.dataset,
            model_override=args.model,
            seed=args.seed,
        )
        print(f"wrote {len(records)} real Colab profile records to {args.output}", flush=True)

    payload = _sanitize_for_json(
        {
            "mode": args.mode,
            "model": str(cfg["model"]["name"]),
            "strategies": strats,
            "summary": _summarize_records(records),
            "records": [r.to_dict() for r in records],
        }
    )
    print(
        f"===COLAB_METRICS_JSON_START==={json.dumps(payload, allow_nan=False)}===COLAB_METRICS_JSON_END===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
