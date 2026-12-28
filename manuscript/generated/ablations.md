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
