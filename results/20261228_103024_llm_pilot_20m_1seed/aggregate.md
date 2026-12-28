# LLM run aggregate

- Source run: `C:\Users\Andrew\Desktop\Andrew's AI research\results\20261228_103024_llm_pilot_20m_1seed`
- Created: 2026-12-28T10:37:03.877386
- Completed runs: 5, failed: 0

| Activation | Seeds | Final val loss (mean ± std) | Best val loss | Event tok/s | Wall tok/s | Step ms (event) | Peak MB | Total params | a mean | b mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gelu | 1 | 2.30512 | 2.30512 | 351033 | 331191 | 23.35 | 1369.5 | 6,884,620 | — | — |
| silu | 1 | 2.41820 | 2.41820 | 355964 | 336211 | 23.02 | 1369.5 | 6,884,620 | — | — |
| relu2 | 1 | 2.25863 | 2.25863 | 265187 | 250889 | 30.89 | 1561.5 | 6,884,620 | — | — |
| crunchrelu | 1 | 2.49258 | 2.49258 | 321207 | 303082 | 25.51 | 1369.5 | 6,884,620 | 0.5474 | -0.7333 |
| crunchrelu_fixed | 1 | 2.57077 | 2.57077 | 252809 | 237616 | 32.40 | 1369.5 | 6,884,620 | — | — |

## Paired final val-loss deltas vs GELU (negative = lower/better)

| Activation | Pairs | Mean Δ (std) | Per-seed Δ |
|---|---:|---:|---|
| crunchrelu | 1 | +0.18747 (0.00000) | +0.18747 |
| crunchrelu_fixed | 1 | +0.26566 (0.00000) | +0.26566 |
| relu2 | 1 | -0.04649 (0.00000) | -0.04649 |
| silu | 1 | +0.11309 (0.00000) | +0.11309 |
