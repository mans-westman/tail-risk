# tailrisk

A lightweight Python toolkit for benchmarking next-session **Value-at-Risk (VaR)** and **Expected Shortfall (ES)** models on a daily return series.

Comparing tail-risk models in ad-hoc notebooks makes it easy to mix warm-up windows, silently drop failed forecasts, or leak future observations. `tailrisk` gives every model the same causal input prefixes, scores all models on the exact same forecast dates, verifies saved artifacts and checkpoints independently, and generates a clean report.

- **Conventions:** signed decimal daily log returns, lower-tail probability `alpha`, supported domain `es <= var < 0`.
- **Included models:** rolling historical simulation, fitted GARCH(1,1)–Student-t, an optional JAX joint MLP, and a small Python adapter contract for plugging in your own model.
- **Release & licence:** `v0.1.1` ([GitHub Release](https://github.com/mans-westman/tail-risk/releases/tag/v0.1.1), [MIT License](LICENSE)); no PyPI release yet. **Install only from this repository** — the PyPI package named `tailrisk` is an unrelated project.

<p align="center">
  <img src="docs/figures/readme/workflow.svg" width="680" alt="Tailrisk workflow: synthetic benchmark or local daily-return CSV and built-in or adapted models enter Run, Verify, Evaluate and Report. Humans and the optional WorkSwarm skill invoke the same CLI." />
</p>

## Quickstart (offline)

Clone the repository, check out the revision you intend to rely on (for example a release tag), and run all commands from the **repository root** (Python `>=3.10`; tested locally on macOS arm64 Python 3.13.15 and in GitHub Actions CI on Ubuntu 24.04 for Python 3.10 and 3.13). Because installation is from the checkout, the commands below must run from that clone — `python -m pip install -e '.[…]'` from an arbitrary directory does not install this toolkit:

```sh
git clone https://github.com/mans-westman/tail-risk.git
cd tail-risk
git checkout v0.1.1   # or the reviewed revision you intend to use
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[baselines,plots]'
```

Run the built-in Student-t GARCH benchmark end to end (no network, API key, or market data needed after install):

```sh
python -m tailrisk run      --config configs/examples/student_t.json --output outputs/my-run
python -m tailrisk verify   --run outputs/my-run
python -m tailrisk evaluate --run outputs/my-run
python -m tailrisk report   --run outputs/my-run --plots
```

Expected output: **41,232** forecast rows (`historical_simulation` and `garch_student_t`), `verify` passing **27/27** applicable checks (`0` unavailable), **24** metric rows on the common scoring mask, plus `report.md`, `report.json`, and 3 PNG plots.

- **Exact tested pins:** use [`requirements-tested.txt`](requirements-tested.txt) (`python -m pip install -r requirements-tested.txt && python -m pip install -e . --no-deps`, from the checkout root).
- **Optional extras** (`baselines`, `plots`, `neural` with `JAX_ENABLE_X64=1`, `data`, `dev`) and measured runtimes: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
- **More offline examples** (`gaussian.json`, `gaussian_ewma.json`, `student_t_mlp.json`, local CSV): [examples/README.md](examples/README.md).
- **Install hints in error messages** name this checkout (`python -m pip install -e '.[<extra>]'` from your clone). That wording ships in the forthcoming reviewed revision; `v0.1.1` messages still suggest the bare extra name. Historical command records keep the wording that was actually executed.

## CLI workflow

| Command | What it does | Main outputs |
|---|---|---|
| `run --config <json> --output <dir>` | Simulates or reads data, fits each model once, generates causal forecasts | `forecasts.csv`, `failures.csv`, `manifest.json`, `checks.json`, `summary.md` |
| `verify --run <dir>` | Re-checks keys, units, hashes, and replays supported models/checkpoints | `artifact_verification.json`, `verification_coverage.json` |
| `evaluate --run <dir>` | Scores saved forecasts on one common mask with FZ0, decomposition, and paired diffs | `metrics.csv`, `score_decomposition.csv`, `paired_scores.csv`, `curve_diagnostics.csv` |
| `report --run <dir> [--plots]` | Renders saved tables into a readable report and optional figures | `report.md`, `report.json`, `plots/*.png` |
| `ingest --config <json> --out <dir>` | Validates a declared local CSV (offline) or downloads a dated market snapshot | `panel.csv`, `data_audit.json` |

`run` refuses nonempty output directories so earlier runs are never overwritten. For exact formulas, check definitions, and table schemas, see [docs/METHODS.md](docs/METHODS.md) and [docs/REPORTING.md](docs/REPORTING.md).

## Bring your own data or model

- **Your own data:** supply a declared `session_date,return` CSV in decimal log units (validated offline without silent sorting or gap filling). See [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).
- **Your own model:** wrap any Python forecasting function in a small adapter (`fit`, `predict_one`, `summary`, plus `ModelSpec`) and register it in JSON as `module:function`—no edits to the runner or evaluator required. Every `predict_one` call receives an owning, read-only causal history copy ending at the forecast origin. See [docs/MODEL_ADAPTER.md](docs/MODEL_ADAPTER.md).

### Worked example: EWMA–Gaussian integration

To see custom integration end to end, follow the [EWMA worked tutorial](docs/TUTORIAL_EWMA.md). It wraps a standalone NumPy/SciPy EWMA forecast ([`examples/bring_your_model/ewma_gaussian.py`](examples/bring_your_model/ewma_gaussian.py)) behind Contract v1 without editing its math and compares it against historical simulation and GARCH-t on synthetic Gaussian GARCH paths:

<p align="center">
  <img src="docs/figures/readme/ewma-use-case.svg" width="680" alt="EWMA integration example: a standalone function is wrapped behind Contract v1, compared with historical simulation and GARCH-t on 499 matched synthetic validation origins at alpha 0.025 (12 VaR exceedances)." />
</p>

*Synthetic Gaussian GARCH validation (`alpha = 0.025`, 499 matched origins, 12 exceedances vs. 43 on EWMA’s 1,437 available origins). Details: [docs/TUTORIAL_EWMA.md](docs/TUTORIAL_EWMA.md) · [evidence/stage2/s26/03_RESULTS.md](evidence/stage2/s26/03_RESULTS.md) · [figure regeneration](docs/figures/readme/README.md).*

## WorkSwarm skill & fresh-agent trial

[`skills/tail-risk-audit/`](skills/tail-risk-audit/SKILL.md) is a regular [openJiuwen WorkSwarm](https://github.com/openJiuwen-ai/jiuwenswarm) skill that drives the exact same CLI commands above and summarizes saved artifacts instead of doing risk math in prose. Self-contained doc copies under `references/` are checked for parity with `python skills/tail-risk-audit/check_references.py`. The numerical CLI runs offline after install; WorkSwarm itself may require network access and model credentials depending on your host configuration.

```sh
cp -R skills/tail-risk-audit ~/.jiuwenswarm/agent/workspace/skills/
# Start a new WorkSwarm session from the repository root and ask it to run a tail-risk audit
```

**Fresh-agent trial:** We installed `skills/tail-risk-audit/` in a live WorkSwarm workspace and asked a fresh agent to integrate the supplied EWMA function from the public docs alone. It wrote `examples/ewma_gaussian_adapter/`, ran both Gaussian examples end to end, and achieved **33/33** applicable verification checks with **26,244/26,244** checkpoint replays (`0` mismatches) and unchanged baseline metric rows (`pandas.DataFrame.equals`). Post-trial review caught a curve-figure path-selection bug (36 merged rows instead of 18), which was fixed with a regression test while preserving the superseded figures for transparency ([03_RESULTS.md](evidence/stage2/s26/03_RESULTS.md) · [04_REPAIR.md](evidence/stage2/s26/04_REPAIR.md)).

## Documentation & interactive demo

| Resource | Link |
|---|---|
| Worked EWMA tutorial | [docs/TUTORIAL_EWMA.md](docs/TUTORIAL_EWMA.md) |
| Model adapter contract (v1) | [docs/MODEL_ADAPTER.md](docs/MODEL_ADAPTER.md) |
| Local CSV data contract | [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) |
| Scoring, backtests & verification | [docs/METHODS.md](docs/METHODS.md) · [docs/REPORTING.md](docs/REPORTING.md) |
| Tested environment & optional extras | [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Offline 3-slide presentation | [demo/README.md](demo/README.md) (`demo/index.html`) |
| Local output policy | [outputs/README.md](outputs/README.md) |

## Scope & limitations

`tailrisk` is a **working research prototype**, not a regulatory control or production risk engine:

- **Trusted local code:** causal prefixes are caller safeguards, not a security sandbox. Verification runs the named checks in [docs/METHODS.md](docs/METHODS.md) rather than certifying a universal absence of leakage.
- **Descriptive comparisons:** synthetic examples verify execution and reuse, not market performance or predictive superiority. Paired FZ0 differences carry no confidence intervals; Kupiec and Christoffersen are VaR-only backtests (no ES-specific backtest or bootstrap inference is included).
- **Evidence boundaries:** in the S2.6 trial, the producing agent had no vision tool; the regenerated PNG figures received assistant visual review on 2026-11-11 (not human inspection), and baseline invariance was checked via `pandas.DataFrame.equals` rather than byte-identical CSVs. For S&P 500 configs (`configs/sp500_run.json`), the 2020–2025 test period has already been exposed in an earlier conventional-model run.

## Licence & attribution

Licensed under the **[MIT License](LICENSE)** ([docs/LICENSING.md](docs/LICENSING.md) lists dependency licences and third-party terms). Market data is never redistributed (`data/` and `outputs/` are gitignored; vendor data terms remain the user’s responsibility). Method references are collected in [docs/METHODS.md](docs/METHODS.md).

Substantial AI assistance (including WorkSwarm) was used during planning, implementation, and review; all claims rest on the reviewed code, tests, and saved execution evidence.
