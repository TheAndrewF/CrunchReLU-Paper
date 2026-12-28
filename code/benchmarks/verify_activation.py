"""Verification and GPU benchmarking harness for custom activation functions.

Enforces the AGENTS.md verification gate:
1. torch.autograd.gradcheck in float64
2. Finite outputs and gradients across [-100, 100] in float32 and bfloat16
3. Clean compilation (forward + backward) with torch.compile(..., fullgraph=True)
4. GPU latency and peak memory comparison against GELU and SiLU using warmup
   runs and torch.cuda.Event(enable_timing=True) under matched seeds/shapes/dtypes
5. Immutable timestamped output directory under results/
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


class CallableActivation(nn.Module):
    """Wraps a stateless activation callable as an nn.Module."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> None:
        super().__init__()
        self.fn = fn
        self._name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)

    def extra_repr(self) -> str:
        return f"fn={self._name}"


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: dict[str, Any]


@dataclass
class BenchmarkRecord:
    activation: str
    param_count: int
    mode: str
    dtype: str
    phase: str
    shape: str
    warmup: int
    iters: int
    mean_ms: float
    median_ms: float
    min_ms: float
    p95_ms: float
    std_ms: float
    peak_mem_mb: float
    vs_gelu_median_ratio: float | None = None
    vs_silu_median_ratio: float | None = None


def set_seed(seed: int) -> None:
    """Set deterministic PyTorch CPU and CUDA seeds."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_run_dir(results_root: Path, run_label: str) -> Path:
    """Create a unique timestamped run directory without overwriting prior runs."""
    results_root.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", run_label).strip("_") or "activation"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{timestamp}_verify_{safe_label}"

    candidate = results_root / base_name
    suffix = 0
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = results_root / f"{base_name}_{suffix:02d}"


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure console + file logger for a single run."""
    logger = logging.getLogger("verify_activation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_activation_factory(
    target: str, init_kwargs: dict[str, Any]
) -> tuple[str, Callable[[], nn.Module]]:
    """Load an activation class, module instance, or callable as a fresh-module factory."""
    if ":" not in target:
        raise ValueError(
            f"Invalid --target '{target}'. Expected 'module.path:ObjectName'."
        )
    module_path, attr_name = target.split(":", 1)
    mod = importlib.import_module(module_path)
    obj = getattr(mod, attr_name)

    if isinstance(obj, type) and issubclass(obj, nn.Module):
        return attr_name, lambda: obj(**init_kwargs)
    if isinstance(obj, nn.Module):
        if init_kwargs:
            raise ValueError("--init-kwargs cannot be used when target is an instance.")
        state = {k: v.detach().clone() for k, v in obj.state_dict().items()}

        def clone_instance() -> nn.Module:
            import copy

            copied = copy.deepcopy(obj)
            if state:
                copied.load_state_dict(state)
            return copied

        return attr_name, clone_instance
    if callable(obj):
        if init_kwargs:
            return attr_name, lambda: CallableActivation(
                lambda x: obj(x, **init_kwargs), attr_name
            )
        return attr_name, lambda: CallableActivation(obj, attr_name)

    raise TypeError(f"Target '{target}' is not an nn.Module subclass, instance, or callable.")


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def check_gradcheck_fp64(
    factory: Callable[[], nn.Module], device: torch.device, seed: int
) -> CheckResult:
    """Verify analytical gradients against finite differences in float64."""
    set_seed(seed)
    module = factory().to(device=device, dtype=torch.float64)
    module.eval()
    x = torch.randn(2, 4, 8, device=device, dtype=torch.float64, requires_grad=True)

    try:
        passed = torch.autograd.gradcheck(
            module, (x,), eps=1e-6, atol=1e-4, rtol=1e-3, raise_exception=True
        )
        return CheckResult(
            name="gradcheck_float64",
            passed=bool(passed),
            details={"device": str(device), "shape": list(x.shape)},
        )
    except Exception as exc:
        return CheckResult(
            name="gradcheck_float64",
            passed=False,
            details={"device": str(device), "error": str(exc)},
        )


def check_range_finiteness(
    factory: Callable[[], nn.Module],
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> CheckResult:
    """Ensure forward outputs and backward gradients remain finite across [-100, 100]."""
    set_seed(seed)
    module = factory().to(device=device, dtype=dtype)
    module.train()

    grid = torch.linspace(-100.0, 100.0, 65536, device=device, dtype=dtype)
    edge_points = torch.tensor(
        [-100.0, -50.0, -10.0, -1e-3, 0.0, 1e-3, 10.0, 50.0, 100.0],
        device=device,
        dtype=dtype,
    )
    x = torch.cat([grid, edge_points]).detach().requires_grad_(True)

    try:
        y = module(x)
        fwd_finite = bool(torch.isfinite(y).all().item())
        y_nan = int(torch.isnan(y).sum().item())
        y_inf = int(torch.isinf(y).sum().item())

        y.float().sum().backward()
        grad_finite = x.grad is not None and bool(torch.isfinite(x.grad).all().item())
        g_nan = int(torch.isnan(x.grad).sum().item()) if x.grad is not None else -1
        g_inf = int(torch.isinf(x.grad).sum().item()) if x.grad is not None else -1

        param_grads_finite = all(
            p.grad is not None and bool(torch.isfinite(p.grad).all().item())
            for p in module.parameters()
            if p.requires_grad
        )
        passed = fwd_finite and grad_finite and param_grads_finite
        return CheckResult(
            name=f"range_finiteness_{str(dtype).removeprefix('torch.')}",
            passed=passed,
            details={
                "range": [-100.0, 100.0],
                "num_elements": int(x.numel()),
                "fwd_finite": fwd_finite,
                "fwd_nan": y_nan,
                "fwd_inf": y_inf,
                "fwd_min": float(y.detach().float().min().item()),
                "fwd_max": float(y.detach().float().max().item()),
                "grad_finite": grad_finite,
                "grad_nan": g_nan,
                "grad_inf": g_inf,
                "param_grads_finite": param_grads_finite,
            },
        )
    except Exception as exc:
        return CheckResult(
            name=f"range_finiteness_{str(dtype).removeprefix('torch.')}",
            passed=False,
            details={"error": str(exc)},
        )


def check_torch_compile_fullgraph(
    factory: Callable[[], nn.Module],
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> CheckResult:
    """Verify forward and backward compile cleanly with torch.compile(..., fullgraph=True)."""
    dtype_label = str(dtype).removeprefix("torch.")
    atol, rtol = (1e-4, 1e-3) if dtype == torch.float32 else (2e-2, 2e-2)

    try:
        torch._dynamo.reset()
        set_seed(seed)
        eager_mod = factory().to(device=device, dtype=dtype)
        set_seed(seed)
        comp_mod = factory().to(device=device, dtype=dtype)
        compiled = torch.compile(comp_mod, fullgraph=True)

        base_x = torch.randn(8, 64, 128, device=device, dtype=dtype)
        x_eager = base_x.clone().detach().requires_grad_(True)
        x_comp = base_x.clone().detach().requires_grad_(True)

        y_eager = eager_mod(x_eager)
        y_eager.float().sum().backward()

        # Run twice to exercise both compilation and cached graph execution.
        for _ in range(2):
            if x_comp.grad is not None:
                x_comp.grad = None
            comp_mod.zero_grad(set_to_none=True)
            y_comp = compiled(x_comp)
            y_comp.float().sum().backward()

        fwd_match = bool(torch.allclose(y_eager, y_comp, atol=atol, rtol=rtol))
        grad_match = bool(
            x_eager.grad is not None
            and x_comp.grad is not None
            and torch.allclose(x_eager.grad, x_comp.grad, atol=atol, rtol=rtol)
        )
        fwd_max_diff = float((y_eager - y_comp).abs().max().item())
        grad_max_diff = (
            float((x_eager.grad - x_comp.grad).abs().max().item())
            if x_eager.grad is not None and x_comp.grad is not None
            else math.nan
        )
        passed = fwd_match and grad_match
        return CheckResult(
            name=f"torch_compile_fullgraph_{dtype_label}",
            passed=passed,
            details={
                "fwd_match": fwd_match,
                "grad_match": grad_match,
                "fwd_max_abs_diff": fwd_max_diff,
                "grad_max_abs_diff": grad_max_diff,
                "atol": atol,
                "rtol": rtol,
            },
        )
    except Exception as exc:
        return CheckResult(
            name=f"torch_compile_fullgraph_{dtype_label}",
            passed=False,
            details={"error": str(exc)},
        )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def benchmark_cuda_phase(
    activation_name: str,
    factory: Callable[[], nn.Module],
    mode: str,
    dtype: torch.dtype,
    phase: str,
    shape: tuple[int, ...],
    warmup: int,
    iters: int,
    seed: int,
    device: torch.device,
) -> BenchmarkRecord:
    """Measure GPU latency and peak memory using warmup + torch.cuda.Event."""
    set_seed(seed)
    module = factory().to(device=device, dtype=dtype)
    param_count = count_parameters(module)
    requires_grad = phase == "fwd_bwd"

    if mode == "compile":
        torch._dynamo.reset()
        runner: Callable[[torch.Tensor], torch.Tensor] = torch.compile(
            module, fullgraph=True
        )
    else:
        runner = module

    x = torch.randn(*shape, device=device, dtype=dtype, requires_grad=requires_grad)

    def step() -> None:
        if requires_grad:
            x.grad = None
            module.zero_grad(set_to_none=True)
            out = runner(x)
            out.sum().backward()
        else:
            with torch.no_grad():
                _ = runner(x)

    for _ in range(warmup):
        step()
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if requires_grad:
            x.grad = None
            module.zero_grad(set_to_none=True)
        start_events[i].record()
        if requires_grad:
            out = runner(x)
            out.sum().backward()
        else:
            with torch.no_grad():
                _ = runner(x)
        end_events[i].record()

    torch.cuda.synchronize(device)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    timings = sorted(s.elapsed_time(e) for s, e in zip(start_events, end_events))

    return BenchmarkRecord(
        activation=activation_name,
        param_count=param_count,
        mode=mode,
        dtype=str(dtype).removeprefix("torch."),
        phase=phase,
        shape="x".join(str(d) for d in shape),
        warmup=warmup,
        iters=iters,
        mean_ms=statistics.fmean(timings),
        median_ms=statistics.median(timings),
        min_ms=timings[0],
        p95_ms=_percentile(timings, 0.95),
        std_ms=statistics.pstdev(timings) if len(timings) > 1 else 0.0,
        peak_mem_mb=peak_mem_mb,
    )


def attach_baseline_ratios(records: list[BenchmarkRecord]) -> None:
    """Annotate every record with median latency ratios vs GELU and SiLU."""
    lookup: dict[tuple[str, str, str, str], float] = {}
    for rec in records:
        if rec.activation in {"GELU", "SiLU"}:
            lookup[(rec.activation, rec.mode, rec.dtype, rec.phase)] = rec.median_ms

    for rec in records:
        gelu_ms = lookup.get(("GELU", rec.mode, rec.dtype, rec.phase))
        silu_ms = lookup.get(("SiLU", rec.mode, rec.dtype, rec.phase))
        rec.vs_gelu_median_ratio = (
            rec.median_ms / gelu_ms if gelu_ms and gelu_ms > 0 else None
        )
        rec.vs_silu_median_ratio = (
            rec.median_ms / silu_ms if silu_ms and silu_ms > 0 else None
        )


def collect_environment_info(device: torch.device) -> dict[str, Any]:
    """Gather Python, PyTorch, CUDA, Triton, and GPU metadata."""
    try:
        import triton

        triton_version = getattr(triton, "__version__", "unknown")
    except Exception:
        triton_version = None

    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "triton_version": triton_version,
        "device": str(device),
    }
    if torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "gpu_name": props.name,
                "compute_capability": list(torch.cuda.get_device_capability(idx)),
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    return info


def write_artifacts(
    run_dir: Path,
    env_info: dict[str, Any],
    checks_by_act: dict[str, list[CheckResult]],
    records: list[BenchmarkRecord],
    args: argparse.Namespace,
) -> None:
    """Persist metrics.csv and summary.json into the timestamped run directory."""
    csv_path = run_dir / "metrics.csv"
    fieldnames = list(BenchmarkRecord.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    summary = {
        "timestamp": datetime.now().isoformat(),
        "args": {
            "target": args.target,
            "baselines_only": args.baselines_only,
            "shape": args.shape,
            "dtypes": args.dtypes,
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
            "skip_compile": args.skip_compile,
        },
        "environment": env_info,
        "verification_checks": {
            act: [asdict(c) for c in checks] for act, checks in checks_by_act.items()
        },
        "benchmarks": [asdict(r) for r in records],
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def run_verification_suite(
    name: str,
    factory: Callable[[], nn.Module],
    device: torch.device,
    dtypes: list[torch.dtype],
    seed: int,
    skip_compile: bool,
    logger: logging.Logger,
) -> list[CheckResult]:
    """Execute all AGENTS.md verification checks for a single activation."""
    param_count = count_parameters(factory())
    logger.info("=== Verifying %s (params=%d) ===", name, param_count)
    if param_count > 0 and name not in {"GELU", "SiLU"}:
        logger.warning(
            "%s has %d learnable parameter(s); remember AGENTS.md requires matching total parameter count against baselines (GELU=0, SiLU=0).",
            name,
            param_count,
        )

    results: list[CheckResult] = []
    grad_res = check_gradcheck_fp64(factory, device=device, seed=seed)
    results.append(grad_res)
    logger.info("[%s] %s: %s", name, grad_res.name, "PASS" if grad_res.passed else f"FAIL ({grad_res.details})")

    for dtype in dtypes:
        fin_res = check_range_finiteness(factory, device=device, dtype=dtype, seed=seed)
        results.append(fin_res)
        logger.info("[%s] %s: %s", name, fin_res.name, "PASS" if fin_res.passed else f"FAIL ({fin_res.details})")

        if not skip_compile:
            comp_res = check_torch_compile_fullgraph(
                factory, device=device, dtype=dtype, seed=seed
            )
            results.append(comp_res)
            logger.info(
                "[%s] %s: %s",
                name,
                comp_res.name,
                "PASS" if comp_res.passed else f"FAIL ({comp_res.details})",
            )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify an activation against AGENTS.md rules and benchmark vs GELU/SiLU."
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target activation as 'module.path:ClassOrFn' (e.g. activations.custom:MyAct).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional display name for the target activation.",
    )
    parser.add_argument(
        "--init-kwargs",
        type=str,
        default="{}",
        help="JSON dict of keyword arguments passed when constructing the target activation.",
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Run verification and benchmarks on GELU and SiLU baselines only.",
    )
    parser.add_argument(
        "--shape",
        type=int,
        nargs="+",
        default=[64, 512, 2048],
        help="Input tensor shape for GPU benchmarks (default: 64 512 2048).",
    )
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=list(DTYPE_MAP.keys()),
        default=["float32", "bfloat16"],
        help="Dtypes to verify and benchmark (default: float32 bfloat16).",
    )
    parser.add_argument("--warmup", type=int, default=25, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=100, help="Timed iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=WORKSPACE_ROOT / "results",
        help="Root directory where timestamped run subdirectories are created.",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Skip torch.compile(fullgraph=True) checks/benchmarks (debug only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.baselines_only and not args.target:
        raise SystemExit("Provide --target module:Name or pass --baselines-only.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for verify_activation.py benchmarks.")

    device = torch.device("cuda:0")
    init_kwargs = json.loads(args.init_kwargs)
    dtypes = [DTYPE_MAP[d] for d in args.dtypes]
    shape = tuple(args.shape)

    activations: list[tuple[str, Callable[[], nn.Module]]] = []
    if args.target:
        loaded_name, factory = load_activation_factory(args.target, init_kwargs)
        target_name = args.name or loaded_name
        activations.append((target_name, factory))
        run_label = target_name
    else:
        run_label = "baselines"

    activations.extend([("GELU", nn.GELU), ("SiLU", nn.SiLU)])

    run_dir = create_run_dir(args.results_dir, run_label)
    logger = setup_logger(run_dir / "verify.log")
    env_info = collect_environment_info(device)
    logger.info("Run directory: %s", run_dir)
    logger.info("Environment: %s", json.dumps(env_info))
    logger.info(
        "Config: shape=%s, dtypes=%s, warmup=%d, iters=%d, seed=%d",
        shape,
        args.dtypes,
        args.warmup,
        args.iters,
        args.seed,
    )

    checks_by_act: dict[str, list[CheckResult]] = {}
    all_passed = True
    for act_name, factory in activations:
        res = run_verification_suite(
            name=act_name,
            factory=factory,
            device=device,
            dtypes=dtypes,
            seed=args.seed,
            skip_compile=args.skip_compile,
            logger=logger,
        )
        checks_by_act[act_name] = res
        if not all(c.passed for c in res):
            all_passed = False

    modes = ["eager"] if args.skip_compile else ["eager", "compile"]
    records: list[BenchmarkRecord] = []
    for mode in modes:
        for dtype in dtypes:
            for phase in ("fwd", "fwd_bwd"):
                for act_name, factory in activations:
                    rec = benchmark_cuda_phase(
                        activation_name=act_name,
                        factory=factory,
                        mode=mode,
                        dtype=dtype,
                        phase=phase,
                        shape=shape,
                        warmup=args.warmup,
                        iters=args.iters,
                        seed=args.seed,
                        device=device,
                    )
                    records.append(rec)

    attach_baseline_ratios(records)
    write_artifacts(run_dir, env_info, checks_by_act, records, args)

    logger.info("=== Benchmark Summary (median ms / peak MB) ===")
    for rec in records:
        gelu_ratio = (
            f"{rec.vs_gelu_median_ratio:.3f}x"
            if rec.vs_gelu_median_ratio is not None
            else "n/a"
        )
        silu_ratio = (
            f"{rec.vs_silu_median_ratio:.3f}x"
            if rec.vs_silu_median_ratio is not None
            else "n/a"
        )
        logger.info(
            "%-14s | %-7s | %-8s | %-7s | median=%7.3f ms (min=%7.3f, p95=%7.3f) | mem=%7.1f MB | vsGELU=%s vsSiLU=%s",
            rec.activation,
            rec.mode,
            rec.dtype,
            rec.phase,
            rec.median_ms,
            rec.min_ms,
            rec.p95_ms,
            rec.peak_mem_mb,
            gelu_ratio,
            silu_ratio,
        )

    logger.info("Verification status: %s", "ALL PASSED" if all_passed else "FAILED")
    logger.info("Artifacts saved to: %s", run_dir)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
