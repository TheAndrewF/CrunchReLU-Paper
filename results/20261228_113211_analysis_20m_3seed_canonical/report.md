# Combined canonical LLM report

- Created: 2026-12-28T11:32:11.501196
- Source directories: `C:\Users\Andrew\Desktop\Andrew's AI research\results\20261228_104256_llm_20m_3seed_main`, `C:\Users\Andrew\Desktop\Andrew's AI research\results\20261228_111407_llm_20m_v2_3seed`
- Completed runs selected: 24

| Activation | Seeds | Final val loss (mean ± std) | Δ vs GELU (mean ± std) | Step ms (event) | Event tok/s | Peak MB | Total params |
|---|---:|---:|---:|---:|---:|---:|---:|
| GELU | 3 | 2.30551 ± 0.00077 | — | 23.03 ± 0.17 | 355851 ± 2658 | 1369.5 ± 0.0 | 6,884,620 |
| SiLU | 3 | 2.42067 ± 0.00460 | +0.11516 ± 0.00443 | 23.09 ± 0.08 | 354796 ± 1156 | 1369.5 ± 0.0 | 6,884,620 |
| ReLU² | 3 | 2.25643 ± 0.00808 | -0.04908 ± 0.00741 | 30.82 ± 0.10 | 265875 ± 888 | 1561.5 ± 0.0 | 6,884,620 |
| CrunchReLU V1 (learned) | 3 | 2.50244 ± 0.00522 | +0.19692 ± 0.00600 | 25.89 ± 0.05 | 316416 ± 577 | 1369.5 ± 0.0 | 6,884,620 |
| CrunchReLU V1 (fixed) | 3 | 2.56519 ± 0.00797 | +0.25968 ± 0.00728 | 32.46 ± 0.18 | 252438 ± 1480 | 1369.5 ± 0.0 | 6,884,620 |
| CrunchReLU V1 ×0.4 (learned) | 3 | 2.47095 ± 0.00244 | +0.16543 ± 0.00290 | 26.18 ± 0.06 | 312924 ± 738 | 1369.5 ± 0.0 | 6,884,620 |
| CrunchReLU V2 (learned) | 3 | 2.30261 ± 0.00485 | -0.00290 ± 0.00440 | 42.97 ± 0.32 | 190670 ± 1407 | 1849.5 ± 0.0 | 6,884,620 |
| CrunchReLU V2 (fixed) | 3 | 2.31064 ± 0.00762 | +0.00513 ± 0.00715 | 39.86 ± 0.08 | 205516 ± 409 | 1753.5 ± 0.0 | 6,884,620 |

## Learned activation parameters by layer (mean across seeds)

- **CrunchReLU V1 (learned)**
  - a: [+1.1745, +1.3677, +0.9952, -0.0230, -0.3629, +0.0231]
  - b: [-0.9874, -1.0332, -1.0239, -0.7089, -0.3811, -0.2115]
- **CrunchReLU V1 ×0.4 (learned)**
  - a: [+1.2363, +1.3500, +1.0402, +0.2237, -0.3093, +0.2113]
  - b: [-0.9530, -0.9556, -1.0039, -0.7550, -0.4535, -0.2394]
- **CrunchReLU V2 (learned)**
  - a: [-0.3468, -0.2965, -0.4094, -0.5916, -0.6511, -0.5390]
  - b: [-0.0155, -0.0025, -0.0076, -0.0251, -0.0559, -0.0787]

## Duplicate (activation, seed) records discarded (cross-run drift check)

| Activation | Seed | Kept | Discarded | Δ val loss (discarded − kept) |
|---|---:|---|---|---:|
| gelu | 1337 | `gelu_seed1337` | `20261228_111407_llm_20m_v2_3seed/gelu_seed1337` | -0.00081 |
| gelu | 1338 | `gelu_seed1338` | `20261228_111407_llm_20m_v2_3seed/gelu_seed1338` | +0.00190 |
| gelu | 1339 | `gelu_seed1339` | `20261228_111407_llm_20m_v2_3seed/gelu_seed1339` | -0.00151 |
