| Activation | Gate | bf16 eager fwd+bwd (ms) | vs GELU | bf16 compile fwd+bwd (ms) | vs GELU |
|---|---|---:|---:|---:|---:|
| CrunchReLU V1 | PASS | 1.040 | 2.90x | 0.572 | 0.96x |
| CrunchReLU V2 | PASS | 1.403 | 5.71x | 0.602 | 1.23x |
| CrunchReLU V1$\times$0.4 | PASS | 0.663 | 2.68x | 0.552 | 1.12x |
| CrunchReLU V3 | PASS | 1.436 | 5.83x | 0.602 | 1.23x |
