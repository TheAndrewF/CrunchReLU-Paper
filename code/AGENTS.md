# Research Workspace Rules (`AGENTS.md`)

This repository contains activation function and neural architecture experiments. All agents and scripts working in this workspace must follow these rules without exception.

## Workspace Layout

- `activations/` — Custom activation modules (`nn.Module` subclasses or functions).
- `models/` — Model definitions and training/evaluation harnesses.
- `benchmarks/` — Verification, profiling, and baseline comparison scripts (start with `benchmarks/verify_activation.py`).
- `results/` — Append-only experiment outputs organized in timestamped run subdirectories.

---

## Mandatory Rules

### 1. Never Overwrite Existing Runs in `results/`
- Every experiment, verification run, or benchmark must write all outputs (logs, CSVs, JSON summaries, checkpoints, and plots) to a new timestamped subdirectory:
  `results/YYYYMMDD_HHMMSS_<run_name>/`
- Never write directly into `results/` root or overwrite/delete an existing run directory. If a timestamp collision occurs, append a unique suffix (e.g. `_01`) rather than overwriting.

### 2. Activation Verification Gate (`activations/`)
Any new or modified activation in `activations/` must pass all three checks (enforced by `benchmarks/verify_activation.py`) before running model training or reporting results:
1. **Analytical vs. Numerical Gradients**: Pass `torch.autograd.gradcheck` in `float64`.
2. **Numerical Stability (`[-100, 100]`)**: Remain strictly finite (zero `NaN` and zero `Inf` values in both forward outputs and backward gradients) across `[-100, 100]` in both `float32` and `bfloat16`.
3. **Full-Graph Compilation**: Compile and execute cleanly (forward and backward) with `torch.compile(..., fullgraph=True)`.
4. **Windows Execution Environment**: Any command involving Triton or `torch.compile` on Windows must run unsandboxed (`BypassSandbox: true` / standard user shell) to avoid `tcc.exe` `WinError 623` (`{Illegal System DLL Relocation}`).

### 3. Strict GPU Latency & Memory Benchmarking
- GPU latency must be measured strictly using explicit **warmup runs**, `torch.cuda.synchronize()`, and `torch.cuda.Event(enable_timing=True)` around the timed region.
- Do not use un-synchronized wall-clock timers (`time.time()` / `time.perf_counter()`) to measure CUDA kernel execution.
- When measuring memory, call `torch.cuda.reset_peak_memory_stats()` before the measured pass and record `torch.cuda.max_memory_allocated()`.

### 4. Matched Baseline Comparisons (`GELU`, `SiLU`)
- Every experiment or benchmark comparing a candidate activation against baselines (`GELU`, `SiLU`) must keep **random seeds**, **batch sizes**, **tensor shapes**, **dtypes**, **optimizer settings** (optimizer type, learning rate, weight decay, betas, schedule), and **parameter counts** strictly matched.
- If a candidate activation introduces learnable parameters, document the parameter delta explicitly and match total model parameter count when comparing model-level performance.
