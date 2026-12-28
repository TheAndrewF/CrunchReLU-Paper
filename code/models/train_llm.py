"""Matched multi-activation small-LLM pretraining harness.

Every invocation writes to a fresh ``results/YYYYMMDD_HHMMSS_<run_label>/``
directory. Each (activation, seed) run gets its own subdirectory with:
- ``config.json``: full model/optimizer/data configuration
- ``metrics.csv``: interval training metrics with CUDA-event step timing
- ``eval.csv``: validation-loss history (CUDA-event timed)
- ``train.log``: full console log
- ``summary.json``: parameter counts, final losses, learned CrunchReLU a/b

GPU step timing follows AGENTS.md: one ``torch.cuda.Event(enable_timing=True)``
pair per training step; timings are read after ``torch.cuda.synchronize()``.
Peak memory uses ``torch.cuda.reset_peak_memory_stats()`` and
``torch.cuda.max_memory_allocated()``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from activations.crunchrelu import CrunchReLU  # noqa: E402
from activations.crunchrelu_variants import CrunchReLUV2, CrunchReLUV3, ScaledCrunchReLUV1  # noqa: E402
from models.gpt import (  # noqa: E402
    GPT,
    GPTConfig,
    activation_label,
    raw_param_count,
)

DEFAULT_DATA_DIR = WORKSPACE_ROOT / "data" / "tinystories_bpe8k"
DEFAULT_RESULTS_DIR = WORKSPACE_ROOT / "results"


@dataclass
class TrainConfig:
    activation: str
    seed: int
    max_tokens: int
    batch_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    d_ff: int
    vocab_size: int
    lr: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    grad_clip: float
    eval_interval: int
    eval_batches: int
    val_batch_size: int
    log_interval: int
    crunch_init_a: float
    crunch_init_b: float
    use_cuda_kernel: bool
    compile_model: bool
    match_parameters: bool
    amp_dtype: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_run_dir(results_root: Path, run_label: str) -> Path:
    """Create a unique timestamped run dir; never reuse or overwrite."""
    results_root.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", run_label).strip("_") or "run"
    base = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_label}"
    candidate = results_root / base
    suffix = 0
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = results_root / f"{base}_{suffix:02d}"


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"train_llm.{log_path}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "platform": sys.platform,
    }
    try:
        import triton

        info["triton"] = getattr(triton, "__version__", "unknown")
    except Exception:
        info["triton"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["vram_gb"] = round(props.total_memory / 1024**3, 2)
        info["compute_capability"] = list(torch.cuda.get_device_capability(0))
    return info


def _safe_subdir_name(label: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", label).strip("_")
    return safe or "run"


def load_token_array(path: Path) -> torch.Tensor:
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    # ~24M tokens -> 192 MB int64 CPU tensor; cheap and avoids per-step casts.
    return torch.from_numpy(np.asarray(arr, dtype=np.int64))


class TokenSampler:
    """Deterministic random contiguous chunks from a flat token array."""

    def __init__(self, tokens: torch.Tensor, block_size: int, seed: int) -> None:
        self.tokens = tokens
        self.block_size = block_size
        self.gen = torch.Generator().manual_seed(seed)
        self.max_start = tokens.numel() - (block_size + 1)
        if self.max_start <= 0:
            raise ValueError("Token array is shorter than one training sequence.")

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(
            0, self.max_start, (batch_size,), generator=self.gen, dtype=torch.long
        )
        idx = starts[:, None] + torch.arange(self.block_size + 1, dtype=torch.long)[None, :]
        seq = self.tokens[idx]
        return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


class ValidationData:
    """Fixed non-overlapping validation chunks shared by every run."""

    def __init__(
        self, tokens: torch.Tensor, block_size: int, batch_size: int, num_batches: int
    ) -> None:
        seqs_needed = batch_size * num_batches
        needed = seqs_needed * (block_size + 1)
        if tokens.numel() < needed:
            raise ValueError(
                f"Validation split has {tokens.numel()} tokens but {needed} are needed."
            )
        self.chunks = tokens[:needed].view(seqs_needed, block_size + 1)
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.block_size = block_size
        self.total_targets = batch_size * num_batches * block_size

    def iter_batches(self, device: torch.device):
        for i in range(self.num_batches):
            chunk = self.chunks[i * self.batch_size : (i + 1) * self.batch_size]
            x = chunk[:, :-1].to(device=device, dtype=torch.long)
            y = chunk[:, 1:].to(device=device, dtype=torch.long)
            yield x, y


def lr_at(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay to min_lr_ratio * lr."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    if total_steps <= cfg.warmup_steps:
        return cfg.lr
    progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def build_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # nanoGPT convention: decay >=2D weights; no decay for biases, LayerNorm,
        # CrunchReLU a/b (0-D), and any parameter-matching dummy padding.
        if name == "param_match_dummy" or param.dim() < 2:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = dict(lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)
    try:
        return torch.optim.AdamW(groups, fused=True, **kwargs)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, **kwargs)


@torch.no_grad()
def evaluate(
    runner: nn.Module,
    val_data: ValidationData,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, float, int]:
    """Return (mean loss, eval elapsed ms via CUDA events, target tokens)."""
    was_training = runner.training
    runner.eval()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    total_loss = 0.0
    total_count = 0
    start.record()
    for x, y in val_data.iter_batches(device):
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            _, loss = runner(x, y)
        count = x.numel()
        total_loss += float(loss.detach().float().item()) * count
        total_count += count
    end.record()
    torch.cuda.synchronize(device)
    if was_training:
        runner.train()
    return total_loss / total_count, start.elapsed_time(end), total_count


def collect_crunch_params(model: GPT) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if isinstance(module, (CrunchReLU, CrunchReLUV2, CrunchReLUV3, ScaledCrunchReLUV1)):
            rows.append(
                {
                    "module": name,
                    "module_class": type(module).__name__,
                    "a": float(module.a.detach().float().cpu().item()),
                    "b": float(module.b.detach().float().cpu().item()),
                    "a_norm": float(module.a.detach().float().cpu().norm().item()),
                    "b_norm": float(module.b.detach().float().cpu().norm().item()),
                }
            )
    return rows


def run_single(
    cfg: TrainConfig,
    *,
    run_dir: Path,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    log: logging.Logger,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LLM training runs.")
    device = torch.device("cuda:0")
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bfloat16 is not supported on this GPU.")
    torch._dynamo.reset()
    set_seed(cfg.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    gpt_cfg = GPTConfig(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        d_ff=cfg.d_ff,
        activation=cfg.activation,
        crunch_init_a=cfg.crunch_init_a,
        crunch_init_b=cfg.crunch_init_b,
        use_cuda_kernel=cfg.use_cuda_kernel,
    )
    # Parameter matching target: the CrunchReLU (learned scalar a,b) variant of
    # the identical backbone. Every activation in the study is padded to this
    # exact total parameter count.
    target_params = None
    if cfg.match_parameters:
        target_params = raw_param_count(replace(gpt_cfg, activation="crunchrelu"))

    model = GPT(gpt_cfg, target_param_count=target_params).to(device)
    model.train()
    raw_params = model.param_count() - model.param_match_dummy_count
    total_params = model.param_count()
    act_params = model.activation_param_count()
    if target_params is not None and total_params != target_params:
        raise AssertionError(
            f"Parameter matching failed: total={total_params}, target={target_params}"
        )

    tokens_per_step = cfg.batch_size * cfg.block_size
    total_steps = math.ceil(cfg.max_tokens / tokens_per_step)
    actual_tokens = total_steps * tokens_per_step

    optimizer = build_optimizer(model, cfg)
    for group in optimizer.param_groups:
        group["lr"] = cfg.lr

    runner: nn.Module = model
    if cfg.compile_model:
        log.info("[%s seed=%d] compiling model (fullgraph=True)...", cfg.activation, cfg.seed)
        runner = torch.compile(model, fullgraph=True)

    train_sampler = TokenSampler(train_tokens, cfg.block_size, seed=cfg.seed + 1000)
    val_data = ValidationData(
        val_tokens,
        block_size=cfg.block_size,
        batch_size=cfg.val_batch_size,
        num_batches=cfg.eval_batches,
    )

    config_record = cfg.to_dict()
    config_record.update(
        {
            "gpt_config": gpt_cfg.to_dict(),
            "activation_label": activation_label(gpt_cfg),
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "actual_tokens": actual_tokens,
            "raw_param_count": raw_params,
            "activation_param_count": act_params,
            "param_match_dummy_count": model.param_match_dummy_count,
            "total_param_count": total_params,
            "target_param_count": target_params,
            "environment": environment_info(),
            "created": datetime.now().isoformat(),
        }
    )
    (run_dir / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    # --- Warmup: triggers torch.compile and Triton autotune outside timing. ---
    warm_x, warm_y = train_sampler.next_batch(cfg.batch_size)
    warm_x, warm_y = warm_x.to(device), warm_y.to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        _, warm_loss = runner(warm_x, warm_y)
    warm_loss.backward()
    optimizer.zero_grad(set_to_none=True)
    del warm_x, warm_y, warm_loss
    torch.cuda.synchronize(device)
    log.info(
        "[%s seed=%d] params=%d (raw=%d, act=%d, dummy=%d) steps=%d tokens=%d",
        cfg.activation,
        cfg.seed,
        total_params,
        raw_params,
        act_params,
        model.param_match_dummy_count,
        total_steps,
        actual_tokens,
    )

    # Validation before step 0 (identical initial model across activations).
    eval_rows: list[dict[str, Any]] = []
    vloss, vms, vcount = evaluate(runner, val_data, device, amp_dtype)
    eval_rows.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "val_loss": vloss,
            "val_ppl": math.exp(min(vloss, 50.0)),
            "eval_ms_event": vms,
            "eval_tokens": vcount,
        }
    )
    log.info("[%s seed=%d] step=0 val_loss=%.5f ppl=%.2f", cfg.activation, cfg.seed, vloss, math.exp(min(vloss, 50.0)))

    metrics_path = run_dir / "metrics.csv"
    metrics_file = metrics_path.open("w", newline="", encoding="utf-8")
    metrics_fields = [
        "step",
        "tokens_seen",
        "lr",
        "train_loss_interval",
        "grad_norm_interval",
        "step_ms_event_mean",
        "step_ms_event_median",
        "step_ms_event_p95",
        "tokens_per_sec_event",
        "peak_mem_allocated_mb",
        "peak_mem_reserved_mb",
        "wall_elapsed_s",
    ]
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=metrics_fields)
    metrics_writer.writeheader()

    # Reset peak memory tracking now that compile/autotune/warmup buffers exist,
    # so the recorded peak reflects the training + eval working set.
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    train_start_wall = time.perf_counter()

    interval_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    interval_loss_sum = 0.0
    interval_grad_norm_sum = 0.0
    interval_count = 0
    last_train_loss = float("nan")
    last_grad_norm = float("nan")

    for step in range(total_steps):
        lr = lr_at(step, total_steps, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        x, y = train_sampler.next_batch(cfg.batch_size)
        x = x.to(device, non_blocking=False)
        y = y.to(device, non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            _, loss = runner(x, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        end_ev.record()
        interval_events.append((start_ev, end_ev))
        interval_loss_sum += float(loss.detach().float().item())
        interval_grad_norm_sum += float(grad_norm.detach().float().item())
        interval_count += 1
        last_train_loss = interval_loss_sum / interval_count
        last_grad_norm = interval_grad_norm_sum / interval_count

        is_last = step == total_steps - 1
        do_log = ((step + 1) % cfg.log_interval == 0) or is_last
        do_eval = (
            ((step + 1) % cfg.eval_interval == 0) or is_last
        ) and (step + 1) < total_steps or is_last
        # Evaluate at fixed step counts (and always at the final step).
        do_eval = ((step + 1) % cfg.eval_interval == 0) or is_last

        if do_log:
            torch.cuda.synchronize(device)
            step_ms = [s.elapsed_time(e) for s, e in interval_events]
            mean_ms = statistics.fmean(step_ms)
            median_ms = statistics.median(step_ms)
            sorted_ms = sorted(step_ms)
            p95_idx = min(len(sorted_ms) - 1, max(0, int(math.ceil(0.95 * len(sorted_ms))) - 1))
            p95_ms = sorted_ms[p95_idx]
            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            peak_reserved = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
            interval_tokens = interval_count * tokens_per_step
            wall_elapsed = time.perf_counter() - train_start_wall
            row = {
                "step": step + 1,
                "tokens_seen": (step + 1) * tokens_per_step,
                "lr": lr,
                "train_loss_interval": interval_loss_sum / interval_count,
                "grad_norm_interval": interval_grad_norm_sum / interval_count,
                "step_ms_event_mean": mean_ms,
                "step_ms_event_median": median_ms,
                "step_ms_event_p95": p95_ms,
                "tokens_per_sec_event": interval_tokens / (sum(step_ms) / 1000.0),
                "peak_mem_allocated_mb": peak_alloc,
                "peak_mem_reserved_mb": peak_reserved,
                "wall_elapsed_s": wall_elapsed,
            }
            metrics_writer.writerow(row)
            metrics_file.flush()
            log.info(
                "[%s seed=%d] step=%d/%d tokens=%d train_loss=%.5f lr=%.3g "
                "step_ms=%.3f tok/s=%.0f peakMB=%.1f wall=%.1fs",
                cfg.activation,
                cfg.seed,
                step + 1,
                total_steps,
                (step + 1) * tokens_per_step,
                row["train_loss_interval"],
                lr,
                mean_ms,
                row["tokens_per_sec_event"],
                peak_alloc,
                wall_elapsed,
            )
            interval_events = []
            interval_loss_sum = 0.0
            interval_grad_norm_sum = 0.0
            interval_count = 0

        if do_eval:
            vloss, vms, vcount = evaluate(runner, val_data, device, amp_dtype)
            eval_rows.append(
                {
                    "step": step + 1,
                    "tokens_seen": (step + 1) * tokens_per_step,
                    "val_loss": vloss,
                    "val_ppl": math.exp(min(vloss, 50.0)),
                    "eval_ms_event": vms,
                    "eval_tokens": vcount,
                }
            )
            log.info(
                "[%s seed=%d] EVAL step=%d tokens=%d val_loss=%.5f ppl=%.2f (%.1f ms)",
                cfg.activation,
                cfg.seed,
                step + 1,
                (step + 1) * tokens_per_step,
                vloss,
                math.exp(min(vloss, 50.0)),
                vms,
            )

    metrics_file.close()
    torch.cuda.synchronize(device)
    total_wall = time.perf_counter() - train_start_wall
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    peak_reserved = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)

    eval_path = run_dir / "eval.csv"
    with eval_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    final_crunch = collect_crunch_params(model)
    summary: dict[str, Any] = {
        "status": "completed",
        "finished": datetime.now().isoformat(),
        "config": config_record,
        "parameter_counts": {
            "raw": raw_params,
            "activation": act_params,
            "param_match_dummy": model.param_match_dummy_count,
            "total": total_params,
            "trainable": model.trainable_param_count(),
            "matched_target": target_params,
        },
        "training": {
            "steps": total_steps,
            "tokens_requested": cfg.max_tokens,
            "tokens_seen": actual_tokens,
            "total_wall_s": total_wall,
            "wall_tokens_per_sec": actual_tokens / total_wall,
            "peak_mem_allocated_mb": peak_alloc,
            "peak_mem_reserved_mb": peak_reserved,
            "final_train_loss_interval": last_train_loss,
            "final_grad_norm_interval": last_grad_norm,
        },
        "validation": {
            "initial": eval_rows[0],
            "final": eval_rows[-1],
            "best": min(eval_rows, key=lambda r: r["val_loss"]),
            "history": eval_rows,
        },
        "crunch_final_params": final_crunch,
        "crunch_init": {
            "init_a": cfg.crunch_init_a,
            "init_b": cfg.crunch_init_b,
            "activation": cfg.activation,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(
        "[%s seed=%d] DONE final_val_loss=%.5f tokens/s(wall)=%.0f peakMB=%.1f wall=%.1fs",
        cfg.activation,
        cfg.seed,
        eval_rows[-1]["val_loss"],
        summary["training"]["wall_tokens_per_sec"],
        peak_alloc,
        total_wall,
    )
    log.info("[%s seed=%d] Crunch final params: %s", cfg.activation, cfg.seed, final_crunch)

    del runner, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def resolve_crunch_init(
    activation: str, init_a: float | None, init_b: float | None
) -> tuple[float, float]:
    if init_a is None:
        default_a = (
            0.0
            if activation
            in {"crunchrelu_v2", "crunchrelu_v2_fixed", "crunchrelu_v3", "crunchrelu_v3_fixed"}
            else 0.5
        )
        init_a = default_a
    if init_b is None:
        init_b = 0.0
    return float(init_a), float(init_b)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", nargs="+", default=["gelu", "silu", "relu2", "crunchrelu"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337])
    parser.add_argument("--run-label", default="llm_pilot")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-tokens", type=int, default=20_000_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument(
        "--crunch-init-a",
        type=float,
        default=None,
        help="Initial a (default: 0.0 for crunchrelu_v2*, 0.5 for other crunchrelu*).",
    )
    parser.add_argument(
        "--crunch-init-b",
        type=float,
        default=None,
        help="Initial b (default: 0.0 for all crunchrelu*).",
    )
    parser.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile(fullgraph=True).")
    parser.add_argument("--no-cuda-kernel", action="store_true", help="Use pure-PyTorch CrunchReLU path.")
    parser.add_argument("--no-match-parameters", action="store_true", help="Disable parameter-count matching (debug only).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.data_dir / "metadata.json"
    if not manifest_path.exists():
        raise SystemExit(f"Data manifest not found: {manifest_path}. Run models/prepare_data.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vocab_size = int(manifest["tokenizer"]["vocab_size"])
    train_tokens = load_token_array(args.data_dir / manifest["train"]["file"])
    val_tokens = load_token_array(args.data_dir / manifest["validation"]["file"])

    common = dict(
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        d_ff=args.d_ff,
        vocab_size=vocab_size,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        val_batch_size=args.val_batch_size,
        log_interval=args.log_interval,
        use_cuda_kernel=not args.no_cuda_kernel,
        compile_model=args.compile,
        match_parameters=not args.no_match_parameters,
        amp_dtype=args.amp_dtype,
    )

    if args.dry_run:
        for act in args.activations:
            init_a, init_b = resolve_crunch_init(act, args.crunch_init_a, args.crunch_init_b)
            for seed in args.seeds:
                print(
                    json.dumps(
                        {
                            "activation": act,
                            "seed": seed,
                            "crunch_init_a": init_a,
                            "crunch_init_b": init_b,
                            **common,
                        },
                        indent=2,
                    )
                )
        return 0

    run_dir = create_run_dir(args.results_dir, args.run_label)
    print(f"Experiment directory: {run_dir}", flush=True)
    env = environment_info()
    run_config = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "data_manifest": manifest,
        "environment": env,
        "created": datetime.now().isoformat(),
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    top_logger = setup_logger(run_dir / "run.log")
    top_logger.info("Experiment directory: %s", run_dir)
    top_logger.info("Environment: %s", json.dumps(env))
    top_logger.info(
        "Data: %d train tokens, %d val tokens, vocab=%d, tokenizer=%s",
        manifest["train"]["tokens"],
        manifest["validation"]["tokens"],
        vocab_size,
        manifest["tokenizer"]["type"],
    )

    runs: list[dict[str, Any]] = []
    used_subdirs: set[str] = set()
    for act in args.activations:
        init_a, init_b = resolve_crunch_init(act, args.crunch_init_a, args.crunch_init_b)
        for seed in args.seeds:
            label_bits = [act]
            if act.startswith("crunchrelu"):
                label_bits.append(f"a{init_a:g}_b{init_b:g}")
            label_bits.append(f"seed{seed}")
            sub = _safe_subdir_name("_".join(label_bits))
            base_sub = sub
            k = 1
            while sub in used_subdirs:
                k += 1
                sub = f"{base_sub}_{k}"
            used_subdirs.add(sub)
            sub_dir = run_dir / sub
            sub_dir.mkdir(parents=True, exist_ok=False)
            log = setup_logger(sub_dir / "train.log")
            cfg = TrainConfig(
                activation=act,
                seed=seed,
                crunch_init_a=init_a,
                crunch_init_b=init_b,
                **common,
            )
            top_logger.info("=== Starting run %s ===", sub)
            try:
                summary = run_single(
                    cfg,
                    run_dir=sub_dir,
                    train_tokens=train_tokens,
                    val_tokens=val_tokens,
                    log=log,
                )
            except Exception as exc:
                log.exception("Run failed: %s", exc)
                failure = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "config": cfg.to_dict(),
                    "finished": datetime.now().isoformat(),
                }
                (sub_dir / "summary.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
                runs.append({"subdir": sub, "summary": failure})
                top_logger.error("Run %s FAILED: %s", sub, exc)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            runs.append({"subdir": sub, "summary": summary})
            top_logger.info(
                "=== Finished run %s: val_loss=%.5f ===",
                sub,
                summary["validation"]["final"]["val_loss"],
            )

    run_summary = {
        "finished": datetime.now().isoformat(),
        "experiment_dir": str(run_dir),
        "run_config": run_config,
        "runs": [
            {
                "subdir": r["subdir"],
                "status": r["summary"].get("status"),
                "activation": r["summary"]["config"]["activation"],
                "seed": r["summary"]["config"]["seed"],
                "summary_path": str(run_dir / r["subdir"] / "summary.json"),
                "final_val_loss": r["summary"].get("validation", {}).get("final", {}).get("val_loss"),
                "training": r["summary"].get("training"),
                "parameter_counts": r["summary"].get("parameter_counts"),
                "crunch_final_params": r["summary"].get("crunch_final_params"),
            }
            for r in runs
        ],
    }
    (run_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    top_logger.info("All runs done. Summary: %s", run_dir / "run_summary.json")
    return 0 if all(r["summary"].get("status") == "completed" for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
