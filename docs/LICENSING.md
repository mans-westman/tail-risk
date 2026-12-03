# Licence and attribution

This project is licensed under the **[MIT License](../LICENSE)** (`Copyright (c) 2026 Mans Westman`), declared in `pyproject.toml` with PEP 639 metadata (`license = "MIT"`, `license-files = ["LICENSE"]`).

## Third-party dependencies

No third-party source code is vendored. The standalone example model `examples/bring_your_model/ewma_gaussian.py` is project-written.

| Package | Role | Licence declared by the distribution |
|---|---|---|
| NumPy | arrays, quantiles | BSD-3-Clause |
| SciPy | distributions, optimisation | BSD-3-Clause |
| pandas | panel and artifact tables | BSD-3-Clause |
| `arch` | GARCH-t maximum likelihood (`baselines`) | NCSA |
| Matplotlib | optional figures (`plots`) | PSF-style Matplotlib licence |
| JAX, Optax | optional MLP training (`neural`) | Apache-2.0 |
| pytest | tests (`dev`) | MIT |
| `pandas_market_calendars` | optional calendar cross-check (`data`) | MIT |

This table reflects declared licences of direct dependencies and is not legal advice. Method and scoring references are cited in [docs/METHODS.md](METHODS.md).

## Code vs. market data

Market data is not redistributed: `data/` and `outputs/` are ignored by Git, example CSVs are generated locally by repository code, and synthetic benchmarks come from the toolkit's own generator. The MIT code licence grants no rights to any external market-data feed a user ingests.
