# Changelog

## 0.4.0 — 2026-12-27

### Changed

- **`pip install polycrunch` now installs all backends and test dependencies
  by default:** `numpy>=1.26`, `torch>=2.2`, `pytest>=8.0`, plus
  `triton>=3.0` on Linux and `triton-windows>=3.1` on Windows (Triton is not
  available on macOS). The `[torch]`, `[cuda]`, and `[dev]` extras remain as
  backwards-compatible aliases; the `[cuda]` extra now uses the same
  platform markers.
- Tests moved from `tests/` into `polycrunch.tests` and are shipped in the
  wheel; run them with `python -m pytest --pyargs polycrunch.tests`.
- README installation instructions updated for the all-inclusive default
  install.

## 0.3.1 — 2026-12-27

### Changed

- GitHub account renamed from `CrunchSolutions` to `TheAndrewF`. Project URLs
  (`Repository`, `Changelog`, and the new `Test Suite` link), author metadata,
  `LICENSE` copyright, and README links now use `TheAndrewF`.
- No runtime code changes.

## 0.3.0 — 2026-12-26

### Renamed

- **PolyReLU is now CrunchReLU.** The activation, functions, classes, and
  Triton kernels use the CrunchReLU name: `CrunchReLU`, `crunchrelu`,
  `crunchrelu_np`, `crunchrelu_np_backward`, `crunchrelu_torch`,
  `crunchrelu_cuda_forward`, `crunchrelu_cuda_backward`,
  `crunchrelu_cuda_autograd`.
- PyPI summary/keywords updated; `polyrelu` is kept as a keyword so old
  searches still find the project. See `PROVENANCE.md` for the naming record.

### Deprecated — PolyReLU aliases kept for remembrance and compatibility

- All PolyReLU-era names still import and work, emitting a `DeprecationWarning`:
  - `polycrunch.polyrelu`, `polycrunch.polyrelu_np`, `polycrunch.polyrelu_np_backward`
  - `polycrunch.numpy.polyrelu_np`, `polycrunch.numpy.polyrelu_np_backward`
  - `polycrunch.torch.PolyReLU` (old scalar-only signature), `polycrunch.torch.polyrelu_torch`
  - `polycrunch.cuda.polyrelu_cuda_forward`, `polycrunch.cuda.polyrelu_cuda_backward`,
    `polycrunch.cuda.polyrelu_cuda_autograd`

### Fixed

- Consolidated duplicate implementations in `polycrunch.numpy`/`polycrunch.torch`
  and their `.ops` modules. `CrunchReLU` (with `per_channel` / `features`) is
  now the single `nn.Module`.
- `polycrunch.cuda.kernels.SUPPORTED_DTYPES` now holds real `torch.dtype`
  objects (or an empty tuple when torch is unavailable) instead of strings.
- Repaired `.gitignore`, which previously contained a literal PowerShell
  here-string.

## 0.2.0 — 2026-12-26

- First public release, published as **PolyReLU**.
