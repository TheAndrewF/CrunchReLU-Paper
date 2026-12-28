# Provenance: PolyReLU → CrunchReLU

`polycrunch` was first published on 2026-12-26 as a library for **PolyReLU**, a
piecewise cubic activation function with independent learnable parameters `a`
and `b`. The name PolyReLU is preserved here on purpose, as the activation's
original name.

## Timeline

| Date (UTC) | Event |
|---|---|
| 2026-12-26 18:14 | `polycrunch` 0.2.0 uploaded to PyPI under the PolyReLU name |
| 2026-12-26 18:25 | `CrunchSolutions/polycrunch` repository created on GitHub |
| 2026-12-26 18:30 | Initial commit `3f1ef6c` — "Initial release v0.2.0" |
| 2026-12-26 | Tag `v0.2.0` marks the final PolyReLU-named release |
| 2026-12-26 | `polycrunch` 0.3.0 renames the activation to **CrunchReLU** |
| 2026-12-27 | GitHub account renamed from `CrunchSolutions` to `TheAndrewF`; repository is now `TheAndrewF/polycrunch` (old repository URLs redirect) |
| 2026-12-27 | `polycrunch` 0.3.1 refreshes PyPI metadata (project URLs, author, README links) to `TheAndrewF` |

## Why the rename

"PolyReLU" is already used for different objects in the literature, so keeping
it would make this work hard to search for and easy to confuse with others:

- **PolyCom / PolyReLU** — Zhuo et al., *Polynomial Composition Activations:
  Unleashing the Dynamics of Large Language Models*, arXiv:2411.03884 (2024),
  defines $\mathrm{PolyReLU}(x) = \sum_{i=0}^{r} a_i \mathrm{ReLU}^i(x)$.
- **PolyRelu for private inference** — Diaa et al., *Fast and Private Inference
  of Deep Neural Networks by Co-designing Activation Functions*,
  arXiv:2306.08538 (2023), uses the name for polynomial approximations of ReLU;
  later work (e.g. ReBoot, NOMAI) follows that usage.

Neither is the same function as the piecewise cubic in this library, which is
why the rename is a disambiguation rather than a correction.

## Where the old name still lives

- **Deprecated aliases** (importable, emit `DeprecationWarning` on use):
  - `polycrunch.polyrelu`, `polycrunch.polyrelu_np`, `polycrunch.polyrelu_np_backward`
  - `polycrunch.numpy.polyrelu_np`, `polycrunch.numpy.polyrelu_np_backward`
  - `polycrunch.torch.PolyReLU`, `polycrunch.torch.polyrelu_torch`
  - `polycrunch.cuda.polyrelu_cuda_forward`, `polycrunch.cuda.polyrelu_cuda_backward`,
    `polycrunch.cuda.polyrelu_cuda_autograd`
- **Search keywords:** `polyrelu` stays in `pyproject.toml` keywords alongside
  `crunchrelu`, and the README/PyPI summary say "formerly PolyReLU".
- **This file**, `CHANGELOG.md`, and the README's "Naming history" section.
- **Immutable history:** PyPI release 0.2.0
  (https://pypi.org/project/polycrunch/0.2.0/) and git tag `v0.2.0`
  (commit `3f1ef6c`) remain untouched and still use the PolyReLU name.
