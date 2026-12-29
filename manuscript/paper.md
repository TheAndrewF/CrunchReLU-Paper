# CrunchReLU: A Controlled Study of Learnable Piecewise-Cubic Activations in Small-Scale Language Model Pretraining

**Andrew Arrabal Ferreira**  
Independent researcher  
Correspondence: <ultraandrew2011@gmail.com> · <https://github.com/TheAndrewF>  
December 2026

## Abstract

Learnable activation functions promise to adapt nonlinearity to the task, but credible claims require matched parameter counts, data order, optimization, and hardware timing. We present a controlled study of *CrunchReLU*, a family of learnable piecewise-cubic activations, in 20M-token pretraining of a 6.88M-parameter GPT-style language model on byte-level BPE TinyStories. The published V1 function is clearly worse than standard baselines: $2.5024 \pm 0.0052$ final validation cross-entropy versus $2.3055 \pm 0.0008$ for GELU and $2.2564 \pm 0.0081$ for $\mathrm{ReLU}^2$ (mean ± sample std over three seeds). Ablations rule out the fused Triton CUDA kernel and output amplitude as causes; a local analysis identifies kinked cubic joins and a large saturating negative branch instead. We derive two smooth replacements. V2 uses a zero negative tail and identity positive tail, obtaining $2.3026 \pm 0.0049$, statistically indistinguishable from GELU. V3 uses a quadratic positive tail and a cubic middle branch matching $\mathrm{ReLU}^2$ in value and slope at $x=1$; it attains 2.2488 ± 0.0108 (learned) and 2.2525 ± 0.0107 (fixed). All three V3 learned seeds finish below $\mathrm{ReLU}^2$, but the three-seed 95% interval includes zero, so we report a small, consistent edge rather than a decisive win. Overall, V2 matches GELU and V3 achieves the best validation loss in this benchmark—better than GELU and slightly ahead of $\mathrm{ReLU}^2$—but only in this small-scale, three-seed setting and without a clear efficiency advantage; this is not evidence of universal or easy superiority. Learned parameters show consistent layer-wise drift, fixed smooth defaults are worse on every seed, and all candidates pass gradient, stability, and full-graph compilation checks. We release code, data cache, every timestamped run, and a SHA-256 manifest.

**Keywords:** activation functions; learnable activations; CrunchReLU; language model pretraining; TinyStories; reproducibility

## 1. Introduction

Activation functions are a small design choice with large consequences for optimization and representational capacity. Since the rectified linear unit (ReLU) (Nair & Hinton, 2010), smooth and gated alternatives such as GELU (Hendrycks & Gimpel, 2016), SiLU/Swish (Ramachandran et al., 2017; Elfwing et al., 2018), and the squared ReLU ($\mathrm{ReLU}^2$) used in Primer (So et al., 2021) have become standard. Learnable activations such as PReLU (He et al., 2015) add a small number of trained shape parameters, and piecewise-polynomial families are attractive because they can be smooth, cheap to evaluate, and expressive.

This paper studies *CrunchReLU*, a learnable piecewise-cubic family distributed in the `polycrunch` package, in a setting where activation comparisons are often confounded by scale, parameter count, initialization, data order, or implementation overhead. We use one GPT backbone, one tokenized dataset, matched seeds and optimizer steps, exact total parameter counts, an explicit verification gate, and CUDA-event timing. We start with the published V1 contract, find that it loses decisively to GELU, SiLU, and $\mathrm{ReLU}^2$, and then ask a careful question: is the deficit caused by the CUDA kernel, by output amplitude, or by the shape of the function itself? The answer motivates a redesign of the activation math, first to V2 (zero negative tail, identity positive tail) and then to V3 (smooth $\mathrm{ReLU}^2$-like quadratic positive tail).

Our contributions are:

1. A matched 20M-token, 6.88M-parameter, three-seed benchmark of ten activation configurations, with exact total parameter matching, an explicit unused parameter padding for parameter-free baselines, layer-wise learned parameter logging, paired seed deltas, and append-only raw results.
2. A diagnostic negative result for the published V1 math. We combine single-seed ablations (no CUDA kernel, alternative tail initialization) with an analytical smoothness check and show that the failure is primarily a shape problem, not a kernel or amplitude artifact.
3. Two repaired families, V2 and V3, with closed-form coefficients enforcing value and slope constraints at the cubic joins. V2 is statistically tied with GELU, while V3 is designed to match the $\mathrm{ReLU}^2$ baseline and reaches 2.2488 versus $2.2564$ (lower is better; all three learned seeds are lower, but see the main results table for paired uncertainty and Section 4.5 for the conservative interpretation).
4. A complete, hash-manifested artifact containing all benchmark code, the exact tokenized data cache, verification outputs, raw per-step logs, plots, environment metadata, and generated tables.

## 2. The CrunchReLU family

### 2.1 Published V1 and its joins

Let $f_{\mathrm{V1}}(x;a,b)$ be the V1 CrunchReLU contract implemented in `polycrunch`:

$$
f_{\mathrm{V1}}(x;a,b)=
\begin{cases}
x, & x>1,\\
(1+a)x-a x^3, & -1\le x\le 1,\\
b(x+1)-1, & x<-1.
\end{cases}
$$

The middle branch is a cubic with $p(-1)=-1$, $p(1)=1$, and endpoint derivative

$$
p'(x)=1+a-3a x^2,\qquad p'(\pm1)=1-2a.
$$

Continuity at the joins holds for all $a,b$. $C^1$ smoothness requires the left tail slope $b$ to equal $p'(-1)=1-2a$ and the right tail slope $1$ to equal $p'(1)=1-2a$. The second condition forces $a=0$, and then the first forces $b=1$. Thus *only* $(a,b)=(0,1)$ makes both joins $C^1$ for the unlearned tail slopes. In particular, the research default $(0.5,0)$ has $p'(\pm1)=0$: it is smooth at $-1$ against the flat tail, but at $+1$ the derivative jumps from $0$ to the identity tail's slope $1$. The package default $(0,0)$ has $p'(\pm1)=1$: it matches the identity tail at $+1$ but jumps against the flat left tail at $-1$. This is a concrete misspecification relative to the smoothness motivation often attached to piecewise-cubic activations.

The shape is also far from ReLU-like for $a=0.5$: on $[-1,1]$, $f=1.5x-0.5x^3$ is negative for all $x\in(-1,0)$ and reaches $-1$ at $x=-1$; below $-1$ it is constant at $-1$ with zero gradient. Thus a large fraction of negative activations carry a large negative magnitude, unlike GELU, SiLU, or $\mathrm{ReLU}^2$, whose negative outputs stay small and vanish in the limit. The figure below visualizes the shapes and derivatives.

![Activation shapes](generated/figures/activation_shapes.png)

*Activation shapes. V1 uses its research default $(a,b)=(0.5,0)$; V2 and V3 use their smooth defaults $(0,0)$. V1's negative branch reaches $-1$ and saturates, unlike GELU, SiLU, and $\mathrm{ReLU}^2$, whose negative outputs stay small.*

![Activation derivatives](generated/figures/activation_derivatives.png)

*Derivatives of the activations above. The V1 derivative jumps at $x=+1$ from 0 to 1; V2 and V3 are $C^1$ at both joins at their defaults.*

### 2.2 V2: zero-tail cubic with identity positive tail

V2 keeps two learnable scalars $(a,b)$ per activation but changes the branch constraints. We require

$$
p(-1)=0,\quad p(1)=1,\quad p'(-1)=a,\quad p'(1)=1,
$$

with $f(x)=x$ for $x>1$ and $f(x)=b(x+1)$ for $x<-1$. Solving for the cubic $p(x)=c_3x^3+c_2x^2+c_1x+c_0$ gives

$$
c_3=\frac{a}{4},\qquad c_2=\frac{1-a}{4},\qquad c_1=\frac12-\frac{a}{4},\qquad c_0=\frac{1+a}{4}.
$$

At $(a,b)=(0,0)$,

$$
f_{\mathrm{V2}}(x;0,0)=
\begin{cases}
0, & x<-1,\\
(x+1)^2/4, & -1\le x\le 1,\\
x, & x>1,
\end{cases}
$$

which is continuous, non-negative, and $C^1$ at both joins. For general $a,b$ the value matches are exact; smoothness at $-1$ additionally requires $a=b$, which holds at the default. V2 is a smooth, learnable, ReLU-like activation with a linear positive tail.

### 2.3 V3: smooth $\mathrm{ReLU}^2$-like cubic with quadratic positive tail

The $\mathrm{ReLU}^2$ baseline is strong in our benchmark, so V3 changes the positive tail to $x^2$ and matches its value and slope at $x=1$:

$$
p(-1)=0,\quad p(1)=1,\quad p'(-1)=a,\quad p'(1)=2,
$$

with $f(x)=x^2$ for $x>1$ and $f(x)=b(x+1)$ for $x<-1$. The cubic coefficients are

$$
c_3=\frac{1+a}{4},\qquad c_2=\frac12-\frac{a}{4},\qquad c_1=\frac14-\frac{a}{4},\qquad c_0=\frac{a}{4}.
$$

At $(a,b)=(0,0)$,

$$
f_{\mathrm{V3}}(x;0,0)=
\begin{cases}
0, & x<-1,\\
x(x+1)^2/4, & -1\le x\le 1,\\
x^2, & x>1.
\end{cases}
$$

This function is $C^1$ at both joins at the default. It has a small negative dip on $(-1,0)$ with minimum approximately $-0.037$ at $x=-1/3$, returns to $0$ at $x=0$, and then grows like $\mathrm{ReLU}^2$ for $x>1$. Thus V3 is a smooth approximation of $\mathrm{ReLU}^2$ whose middle-branch skew and negative dip are controlled by $a$; $p(0)=a/4$ shifts the zero crossing when $a\neq0$. For general $a,b$, value matching holds at both joins and slope matching holds at $+1$ for every $a$; smoothness at $-1$ requires $b=a$, as in V2.

### 2.4 Diagnostic control: scaled V1

To test whether V1's deficit is mainly an output-amplitude mismatch, we include a fixed control $\mathrm{V1}\times0.4$: the exact V1 contract multiplied by $0.4$, with trainable $(a,b)$ and the fused CUDA path in eager mode. This changes only the output scale, not the location of the kink or the shape of the negative branch.

## 3. Methods: matched experimental protocol

### 3.1 Data

We use the TinyStories dataset (Eldan & Li, 2023) with a byte-level BPE tokenizer of vocabulary size 8192 (EOS id 0), built with the Hugging Face tokenizers library (Hugging Face, 2020) and trained on 20,000 stories. A deterministic cache contains 24,000,000 training tokens and 2,000,000 validation tokens; `metadata.json` records the token counts, tokenizer settings, and SHA-256 hashes of `tokenizer.json`, `train.bin`, and `val.bin`. Training batches are 32 contiguous sequences of length 256, sampled uniformly from the training stream with a seed-specific generator. Each optimization step therefore processes 8192 tokens. We run 2442 steps, i.e. 20,004,864 tokens. Validation loss is computed on a fixed set of $32\times32=1024$ sequences (262,144 target tokens) shared by all runs.

### 3.2 Model and exact parameter matching

The backbone is a decoder-only GPT with vocabulary 8192, context length 256, 6 layers, 4 attention heads, embedding dimension 256, and MLP hidden dimension 1024. It uses tied input/output embeddings, no linear or LayerNorm biases, pre-LayerNorm blocks, causal scaled dot-product attention, GELU/SiLU/$\mathrm{ReLU}^2$ or a CrunchReLU variant in each MLP, and GPT-2-style residual projection initialization. The raw backbone has 6,884,608 parameters. A learned scalar-activation variant adds one $(a,b)$ pair per layer: 6 layers × 2 = 12 parameters, for a total of 6,884,620. Parameter-free baselines and fixed-parameter variants receive an explicit unused, zero-initialized vector `param_match_dummy` of 12 trainable parameters, so every run has exactly 6,884,620 total parameters; the dummy receives no gradient and is excluded from the forward pass. We record raw, activation, dummy, and total counts in every `summary.json`.

### 3.3 Optimization

All runs use AdamW (Loshchilov & Hutter, 2019) with $\beta_1=0.9$, $\beta_2=0.95$, weight decay $0.1$, gradient clipping at norm $1.0$, and a base learning rate of $10^{-3}$. The schedule has 100 linear warmup steps and cosine decay to 10% of the base rate. Weight decay is applied to matrices with at least two dimensions; biases, LayerNorm parameters, 0-D activation parameters, and the parameter-matching dummy are in the no-decay group. Forward passes use `torch.autocast` in bfloat16; parameters and optimizer states are kept in fp32. All main runs use eager execution without `torch.compile`, so every activation is measured under the same training harness. We use seeds 1337, 1338, and 1339.

### 3.4 Verification gate and timing

Before any LLM run, each new or modified activation must pass the workspace verification gate in `benchmarks/verify_activation.py`:

1. `torch.autograd.gradcheck` in float64;
2. forward and backward finiteness over a 65,536-point grid on $[-100,100]$ in float32 and bfloat16, with zero NaN/Inf values;
3. forward and backward agreement with `torch.compile(fullgraph=True)` in float32 and bfloat16.

The same harness measures isolated activation latency with 25 warmup iterations, 100 timed iterations, explicit CUDA events, and peak allocated memory via `reset_peak_memory_stats` / `max_memory_allocated`. The reporting shape is $16\times256\times1024$ in bfloat16. For LLM training, each step is timed with one CUDA-event pair around the forward, backward, clipping, and optimizer step; reported step time is the mean over steady-state intervals (excluding the first logged interval). Peak memory is recorded after warmup. All runs are executed on one NVIDIA RTX 5060 Ti 16GB GPU with PyTorch 2.12 (CUDA 12.8), Triton 3.9, Python 3.12, on Windows.

### 3.5 Metrics and aggregation

The primary metric is final validation cross-entropy loss in nats per token. Lower is better. We report mean and sample standard deviation over seeds, and paired per-seed differences versus GELU and $\mathrm{ReLU}^2$. Because runs are matched by seed, paired differences have lower variance than independent comparisons. We also report event-timed ms/step, event tokens/s, and peak allocated MB. The canonical report combines completed runs from the main, V2, and V3 experiment directories; when a baseline seed appears in multiple directories, the first directory is kept and the duplicate is listed in a drift-check table. No run directory is overwritten or edited.

### 3.6 Use of AI tools

Generative AI and AI-assisted coding tools, including OpenCode coding agents, were used during this work for software implementation, experiment orchestration, data-analysis scripting, and drafting and editing of the manuscript and artifact documentation. The author reviewed the outputs, checked the reported numerical results against the canonical analysis report, and takes full responsibility for the manuscript, code, and data.

## 4. Results

### 4.1 Verification and isolated latency

All candidate activations pass every gate check in float64, float32, and bfloat16. The table below reports isolated bf16 forward+backward median latency and the ratio to GELU. V1's fused Triton path is $2.90\times$ GELU eagerly in the gate run summarized here; an earlier run of the identical code measured $2.45\times$, reflecting run-to-run timing noise. V2 and V3 are $5.71\times$ and $5.83\times$ in eager pure PyTorch. Under `torch.compile(fullgraph=True)`, isolated latency falls to $0.552$–$0.602$ ms, i.e. $0.96$–$1.23\times$ same-run GELU; V1's below-one ratio reflects near-identical pure-PyTorch latency ($0.572$ vs. $0.599$ ms) and timing variance rather than a systematic speedup. These are activation-only numbers; they should not be confused with full training-step overhead in Section 4.6.

| Activation | Gate | bf16 eager fwd+bwd (ms) | vs GELU | bf16 compile fwd+bwd (ms) | vs GELU |
|---|---|---:|---:|---:|---:|
| CrunchReLU V1 | PASS | 1.040 | 2.90x | 0.572 | 0.96x |
| CrunchReLU V2 | PASS | 1.403 | 5.71x | 0.602 | 1.23x |
| CrunchReLU V1$\times$0.4 | PASS | 0.663 | 2.68x | 0.552 | 1.12x |
| CrunchReLU V3 | PASS | 1.436 | 5.83x | 0.602 | 1.23x |

### 4.2 Single-seed pilot and diagnostic ablations

The pilot run (seed 1337, 20M tokens) confirmed the expected ranking and ruled out obvious implementation confounds. GELU scored 2.30512, $\mathrm{ReLU}^2$ 2.25863, SiLU 2.41820, V1 2.49258, and fixed V1 $(a,b)=(0.5,0)$ 2.57077. Three single-seed controls clarify V1: (i) disabling the fused CUDA kernel path for V1 changes the final loss from 2.49258 to 2.48291, so the Triton kernel is not the cause; (ii) initializing the left tail slope $b=1.0$ gives 2.57450 and $b=0.1$ gives 2.50661, so initialization of $b$ does not repair V1; (iii) scaling V1 by 0.4 gives a three-seed mean of 2.47095, improving V1 by only 0.0315 nats while leaving it 0.0462 nats worse than GELU at the same seeds. Amplitude is therefore a secondary effect; the shape of the function is the main problem. The completed V2-fixed single-seed rerun scored 2.30488, essentially tied with GELU; V3's single-seed screen scored 2.25910 (learned) and 2.26276 (fixed), close to $\mathrm{ReLU}^2$'s 2.26296 on the same seed. The interrupted V2-fixed attempt is retained in the raw archive but excluded from all reported means.

| Run | Final val loss |
|---|---:|
| Pilot, GELU | 2.30512 |
| Pilot, CrunchReLU V1 (learned) | 2.49258 |
| Pilot, CrunchReLU V1 (fixed) | 2.57077 |
| Pilot, ReLU² | 2.25863 |
| V1 no CUDA kernel (pure PyTorch) | 2.48291 |
| V1 init b=1.0 | 2.57450 |
| V1 init b=0.1 | 2.50661 |
| V2 learned (single seed) | 2.29938 |
| V2 fixed (single-seed rerun) | 2.30488 |
| V3 learned (single seed) | 2.25910 |
| V3 fixed (single seed) | 2.26276 |

### 4.3 Main matched benchmark

The main table and validation curves summarize the canonical three-seed comparison. GELU reaches $2.3055 \pm 0.0008$ and $\mathrm{ReLU}^2$ reaches $2.2564 \pm 0.0081$; SiLU is worse at $2.4207 \pm 0.0046$. V1 learned scores $2.5024 \pm 0.0052$ (paired $\Delta$ versus GELU $+0.1969 \pm 0.0060$) and fixed V1 scores $2.5652 \pm 0.0080$. The scaled V1 control improves the mean to $2.4710 \pm 0.0024$ but remains far behind GELU ($+0.1654$). Thus the published V1 contract is clearly not competitive in this setting.

Repeated runs also expose run-to-run GPU nondeterminism. Baseline duplicates differ from the kept runs by at most 0.0025 nats (GELU) and 0.0022 nats ($\mathrm{ReLU}^2$), and the V3 single-seed screen differs from the corresponding seed of the three-seed run by 0.0039 (learned) and 0.0045 (fixed) nats. These drifts are small relative to the V1 deficit but comparable to the V3–$\mathrm{ReLU}^2$ gap, reinforcing our conservative interpretation of that gap.

| Activation | Val loss | Δ vs GELU | Δ vs ReLU² | ms/step | Peak MB |
|---|---:|---:|---:|---:|---:|
| GELU (n=3) | 2.3055 ± 0.0008 | -- | +0.0491 ± 0.0074 | 23.03 | 1369.5 |
| SiLU (n=3) | 2.4207 ± 0.0046 | +0.1152 ± 0.0044 | +0.1642 ± 0.0101 | 23.09 | 1369.5 |
| ReLU² (n=3) | 2.2564 ± 0.0081 | -0.0491 ± 0.0074 | -- | 30.82 | 1561.5 |
| CrunchReLU V1 (learned) (n=3) | 2.5024 ± 0.0052 | +0.1969 ± 0.0060 | +0.2460 ± 0.0130 | 25.89 | 1369.5 |
| CrunchReLU V1 (fixed) (n=3) | 2.5652 ± 0.0080 | +0.2597 ± 0.0073 | +0.3088 ± 0.0005 | 32.46 | 1369.5 |
| CrunchReLU V1 ×0.4 (learned) (n=3) | 2.4709 ± 0.0024 | +0.1654 ± 0.0029 | +0.2145 ± 0.0102 | 26.18 | 1369.5 |
| CrunchReLU V2 (learned) (n=3) | 2.3026 ± 0.0049 | -0.0029 ± 0.0044 | +0.0462 ± 0.0086 | 42.97 | 1849.5 |
| CrunchReLU V2 (fixed) (n=3) | 2.3106 ± 0.0076 | +0.0051 ± 0.0072 | +0.0542 ± 0.0100 | 39.86 | 1753.5 |
| CrunchReLU V3 (learned) (n=3) | 2.2488 ± 0.0108 | -0.0567 ± 0.0101 | -0.0076 ± 0.0035 | 45.29 | 1849.5 |
| CrunchReLU V3 (fixed) (n=3) | 2.2525 ± 0.0107 | -0.0531 ± 0.0099 | -0.0040 ± 0.0037 | 42.49 | 1753.5 |

![Validation loss curves](generated/figures/val_loss_curves.png)

*Validation cross-entropy curves (mean ± std over three seeds). The curves separate early and preserve the ranking through 20M tokens. V1 variants are the upper cluster; V2 overlaps GELU; V3 is slightly below $\mathrm{ReLU}^2$.*

![Final validation loss](generated/figures/final_val_loss.png)

*Final validation loss in nats/token at 20,004,864 tokens (mean ± std over three seeds). Lower is better.*

### 4.4 V2 matches GELU

V2 learned scores $2.3026 \pm 0.0049$, a paired difference of $-0.0029 \pm 0.0044$ versus GELU; a 95% $t$-interval from three seeds spans zero. V2 fixed $(a,b)=(0,0)$ scores $2.3106 \pm 0.0076$ ($\Delta$ versus GELU $+0.0051 \pm 0.0072$). Within V2, learning $(a,b)$ is consistently better than the fixed default on every seed, by $-0.0062$, $-0.0067$, and $-0.0112$ nats (mean $-0.0080 \pm 0.0028$). The learned shift is also structured: $a$ moves negative in every layer, from roughly $-0.35$ in the first three blocks to $-0.65$ in block 4 and $-0.54$ in block 5; $b$ stays close to zero but becomes slightly negative ($-0.056$ and $-0.079$) in the last two blocks. This is a modest but consistent optimization benefit, while the final loss is statistically tied with GELU.

### 4.5 V3 matches or slightly exceeds the $\mathrm{ReLU}^2$ baseline

V3 learned reaches 2.2488 ± 0.0108 and V3 fixed reaches 2.2525 ± 0.0107, compared with $\mathrm{ReLU}^2$'s $2.2564 \pm 0.0081$. The paired learned-minus-$\mathrm{ReLU}^2$ difference is -0.0076 ± 0.0035; V3 learned is lower than $\mathrm{ReLU}^2$ on all three seeds. With only three paired seeds, however, the two-sided 95% $t$ interval for that difference still includes zero, so we report a small, consistent edge rather than a decisive improvement. V3 fixed has paired difference -0.0040 ± 0.0037 versus $\mathrm{ReLU}^2$ (one seed marginally higher). Learning $(a,b)$ is better than the fixed smooth default within V3 on every seed, by -0.0037 ± 0.0005 nats. The learned-minus-GELU difference is -0.0567 ± 0.0101. Thus V3 recovers all of the $\mathrm{ReLU}^2$ advantage over GELU and SiLU with a $C^1$ piecewise-cubic function. Its learned parameters again drift negative in the deeper layers; the exact per-seed loss table is in Appendix A. We treat V3 as matching or slightly exceeding $\mathrm{ReLU}^2$ at this scale, not as establishing a general win.

### 4.6 Learned parameter trajectories

The final learned parameters are shown below. V1's parameters do not approach the only $C^1$ setting $(a,b)=(0,1)$: early layers learn $a\approx 1.2$–$1.4$ and $b\approx-1$, deeper layers move toward $a\approx-0.3$ and a smaller negative $b$. V2 and V3 learn smaller negative $a$ values, concentrated in deeper blocks, and $b$ stays near zero except in the final blocks. This supports the interpretation that a negative left-end slope $a$ and a deeper negative dip help the MLP layers while the tail slope $b$ is far less important. It also shows why fixing the smooth default can leave a small but repeatable deficit.

![Learned parameters by layer](generated/figures/learned_params_by_layer.png)

*Learned final parameters by transformer block, averaged over three seeds (shaded band: std across seeds). V1's deviations from its default are large; V2/V3 learn a consistent negative shift in deeper blocks with small tail slopes.*

- **CrunchReLU V1 (learned)**
  - a: [+1.175, +1.368, +0.995, -0.023, -0.363, +0.023]
  - b: [-0.987, -1.033, -1.024, -0.709, -0.381, -0.212]
- **CrunchReLU V1 ×0.4 (learned)**
  - a: [+1.236, +1.350, +1.040, +0.224, -0.309, +0.211]
  - b: [-0.953, -0.956, -1.004, -0.755, -0.454, -0.239]
- **CrunchReLU V2 (learned)**
  - a: [-0.347, -0.296, -0.409, -0.592, -0.651, -0.539]
  - b: [-0.016, -0.003, -0.008, -0.025, -0.056, -0.079]
- **CrunchReLU V3 (learned)**
  - a: [-0.135, -0.001, -0.025, -0.246, -0.293, -0.256]
  - b: [+0.024, -0.010, -0.005, -0.001, -0.051, -0.100]

### 4.7 Training-step efficiency

Under the matched eager harness, GELU trains at $23.03 \pm 0.17$ ms/step (355,851 event-timed tokens/s) and $\mathrm{ReLU}^2$ at $30.82 \pm 0.10$ ms/step. V1 learned is $25.89 \pm 0.05$ ms/step, V2 learned $42.97 \pm 0.32$ ms/step, V3 learned 45.29 ± 0.04 ms/step. Peak allocated memory is 1369.5 MB for GELU and V1, 1849.5 MB for V2 learned, 1753.5 MB for V2 fixed, and 1849.5 ± 0.0 MB for V3 learned. The extra PyTorch elementwise/clamp/where intermediates and autograd graph dominate the eager cost of V2/V3. A fused Triton kernel for the V2/V3 polynomials is a natural extension; the isolated compile results show that fusion is promising, but we make no whole-model efficiency claim for V2/V3 in this version.

## 5. Discussion

**Why V1 fails.** The negative result is not a kernel problem. V1's cubic has endpoint slope $1-2a$, which cannot match both the identity tail and the chosen left-tail slope except at $(a,b)=(0,1)$; at the tested defaults one join is kinked, and the negative branch carries large magnitude with a saturated tail. Both smoothness and shape therefore work against V1. V2 and V3 restore smooth joins and ReLU-family range behavior by construction, and they recover GELU and $\mathrm{ReLU}^2$-level loss respectively. The three-seed evidence is stronger than the single-seed pilot because seed variance is small (std $0.0008$–$0.0081$), so the V1 gap of roughly 0.20 nats is far outside seed noise.

**Is learning needed?** Fixed V2 and V3 are close to their learned counterparts, but the learned variants are consistently better within each family (V2 by 0.0080 nats on all three seeds; V3 by -0.0037 ± 0.0005 nats on all three seeds). The parameters are not merely restoring a default: they move by several tenths in $a$ in deeper blocks. The practical cost is tiny (12 extra scalar parameters, or 0.00017% of the model), though we pad baselines to the same total count to keep the comparison exact. The gap between learned and fixed is much smaller than the gap between V1 and V2/V3, indicating that the choice of branch structure matters more than per-layer adaptation at this scale.

**Overall verdict.** The defensible reading is that CrunchReLU V2 matches GELU, and V3 achieves the best validation loss in this benchmark—better than GELU and slightly ahead of $\mathrm{ReLU}^2$—but only in this small-scale setting, with three seeds and without a clear efficiency advantage. V3 beats GELU by $0.0567$ nats, and every V3 learned seed is below every GELU seed; against $\mathrm{ReLU}^2$ the mean edge is $0.0076$ nats and the paired interval includes zero. V2 is statistically tied with GELU, V1 is clearly worse, and V2/V3 are slower and use more peak memory than both GELU and $\mathrm{ReLU}^2$ in eager training (Section 4.7). This is a competitive activation result in one controlled setting, not evidence that CrunchReLU is universally or easily superior across scales and hardware.

**Limitations.** This is a single small-scale setting: one dataset (TinyStories), a 6.88M-parameter GPT, 20M training tokens, a single tokenizer, and a single GPU architecture. We do not claim that V3 beats $\mathrm{ReLU}^2$ at larger scale or that these rankings transfer to other model families; in fact, our conservative reading is that V2 matches GELU and V3 matches or slightly exceeds $\mathrm{ReLU}^2$, with the V3 edge within three-seed uncertainty. The number of tokens is short by modern standards, and the model is tiny by design so that many controlled runs are feasible. Only three seeds are used; paired differences are reported, but confidence intervals from three pairs are wide. We did not sweep learning rates or initialization per activation; all variants share one optimization recipe, which favors a fair comparison but may not be optimal for each shape. Validation uses a single fixed 262,144-token sample from the validation stream, and we report no downstream task or generation metrics. Finally, V2/V3 are eager PyTorch at training scale; isolated compilation results do not imply end-to-end speedups.

**What would make a stronger claim.** A larger-scale replication (multiple model sizes, longer training, more seeds, downstream or held-out perplexity, and a fused kernel) would test whether the V3 shape retains an advantage over $\mathrm{ReLU}^2$ rather than merely tying it. Because V3's negative dip and curvature are learnable, a natural next experiment is to test whether learned $(a,b)$ yields gains under distribution shift or in the low-data regime, where GELU and $\mathrm{ReLU}^2$ have different inductive biases.

## 6. Conclusion

CrunchReLU V1, as published, is a clear negative result under matched small-GPT pretraining: it is about 0.20 nats worse than GELU and 0.25 nats worse than $\mathrm{ReLU}^2$ at 20M tokens, and the deficit is not caused by its CUDA kernel or output amplitude. Analyzing the joins exposes a structural flaw in the V1 cubic. Two smooth repairs follow directly: V2, a zero-tail cubic with identity positive tail, matches GELU; V3, a smooth $\mathrm{ReLU}^2$-like cubic with quadratic positive tail, reaches 2.2488 versus $\mathrm{ReLU}^2$'s $2.2564$—lower on all three seeds, though not decisive at three seeds. The overall verdict is that V2 matches GELU and V3 achieves the best validation loss in this benchmark—better than GELU and slightly ahead of $\mathrm{ReLU}^2$—but only in this small-scale, three-seed setting and without a clear efficiency advantage; this is not evidence of universal or easy superiority across scales and hardware. We release every code file, data artifact, verification run, and timestamped result needed to reproduce these claims.

## Code and Data Availability

The complete reproducibility artifact—benchmark code, exact tokenized data cache, verification runs, raw training outputs, figures, environment metadata, manuscript sources, and a SHA-256 manifest—is publicly available at <https://github.com/TheAndrewF/CrunchReLU-Paper> under release `v1.0.1`. The included `README.md` documents the reproduction pipeline, and the manuscript source and compiled PDF are in the `manuscript/` directory.

## Appendix A. Per-seed results

| Activation | Seed 1337 | Seed 1338 | Seed 1339 | Mean ± std |
|---|---:|---:|---:|---:|
| GELU | 2.30574 | 2.30465 | 2.30614 | 2.3055 ± 0.0008 |
| SiLU | 2.41618 | 2.42047 | 2.42537 | 2.4207 ± 0.0046 |
| ReLU² | 2.26296 | 2.24739 | 2.25894 | 2.2564 ± 0.0081 |
| CrunchReLU V1 (learned) | 2.50046 | 2.50836 | 2.49849 | 2.5024 ± 0.0052 |
| CrunchReLU V1 (fixed) | 2.57119 | 2.55614 | 2.56825 | 2.5652 ± 0.0080 |
| CrunchReLU V1 ×0.4 (learned) | 2.46822 | 2.47292 | 2.47169 | 2.4709 ± 0.0024 |
| CrunchReLU V2 (learned) | 2.29938 | 2.30026 | 2.30819 | 2.3026 ± 0.0049 |
| CrunchReLU V2 (fixed) | 2.30558 | 2.30694 | 2.31941 | 2.3106 ± 0.0076 |
| CrunchReLU V3 (learned) | 2.25516 | 2.23630 | 2.25491 | 2.2488 ± 0.0108 |
| CrunchReLU V3 (fixed) | 2.25821 | 2.24014 | 2.25901 | 2.2525 ± 0.0107 |

## Appendix B. Complete learned parameter values

See `generated/learned_params.md` and the `crunch_final_params` field of each run's `summary.json`. The table in Section 4.6 rounds means to two decimals.

## Appendix C. Artifact layout and reproduction

The reproducibility artifact contains:

- `code/`: activation modules, GPT backbone, training harness, verification gate, aggregation and plotting scripts, and the `polycrunch` 0.4.0 source/wheel snapshot;
- `data/tinystories_bpe8k/`: tokenizer, binary token caches, and metadata with hashes;
- `results/`: every append-only run directory, including verification runs, smoke tests, the pilot, ablations, all three-seed runs, and analysis reports;
- `figures/`: copies of every generated figure;
- `environment/`: Python/PyTorch/CUDA/Triton versions, `pip freeze`, and public repository revisions;
- `manuscript/`: LaTeX source, compiled PDF, Markdown and HTML renderings, and generated tables and figures;
- `MANIFEST.sha256`: SHA-256 digest of every file in the snapshot.

The scripts resolve `data/` and `results/` relative to the code root; to rerun from the artifact, copy `code/` into an empty working directory and place `data/` inside it alongside `models/`. The repository `README.md` gives the exact commands.

All LLM runs use the same core command template (the console log cadence was 100 steps for the main runs and 1000 for the V2/V3 runs; it does not enter optimization or evaluation):

```
python models/train_llm.py --activations <names> --seeds 1337 1338 1339 \
  --run-label <label> --max-tokens 20000000 --eval-interval 250 \
  --eval-batches 32 --val-batch-size 32
```

The canonical tables are regenerated from the append-only `report.json` by `benchmarks/build_paper_assets.py`; the report itself is produced by `benchmarks/paper_report.py` from the source run directories. The canonical report is `20261228_131037_analysis_20m_3seed_canonical_final/` and combines:

- `results/20261228_104256_llm_20m_3seed_main/`
- `results/20261228_111407_llm_20m_v2_3seed/`
- `results/20261228_113814_llm_20m_v3_3seed/`

## Author Contributions

Conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, and project administration: Andrew Arrabal Ferreira. Writing—original draft preparation and writing—review and editing: Andrew Arrabal Ferreira. The author has read and agreed to the submitted version of the manuscript.

## Funding

This research received no external funding.

## Conflicts of Interest

The author declares no conflicts of interest.

## References

- Eldan, R., & Li, Y. (2023). TinyStories: How small can language models be and still speak coherent English? *arXiv:2305.07759*.
- Elfwing, S., Uchibe, E., & Doya, K. (2018). Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. *Neural Networks*, 107, 3–11.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. *ICCV*.
- Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv:1606.08415*.
- Hugging Face. (2020). tokenizers: Fast tokenizers for research and production. <https://github.com/huggingface/tokenizers>.
- Karpathy, A. (2022). nanoGPT. <https://github.com/karpathy/nanoGPT>.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. *ICML*.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. *OpenAI Blog*.
- Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions. *arXiv:1710.05941*.
- Shazeer, N. (2020). GLU variants improve transformer. *arXiv:2002.05202*.
- So, D., Mąnik, W., Liu, H., Dai, Z., Shazeer, N., & Le, Q. V. (2021). Primer: Searching for efficient transformers for language modeling. *arXiv:2109.08668*.
- Tillet, P., Kung, H.-T., & Cox, D. (2019). Triton: An intermediate language and compiler for tiled neural network computations. *MAPS*.
