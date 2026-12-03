# README figures

`workflow.svg` and `ewma-use-case.svg` are embedded in the root README, alongside 2× PNG previews (`workflow.png`, `ewma-use-case.png`). `generate.py` is the editable Matplotlib source for both figures.

## Regenerating

From the repository root, with the `plots` extra installed (`python -m pip install -e '.[plots]'`):

```sh
python docs/figures/readme/generate.py
```

The script reads the embedded `<script id="evidence">` JSON from [demo/index.html](../../../demo/index.html), so it runs from a fresh clone without `outputs/` and never fits or scores models.

To cross-check the embedded coordinates against a local EWMA run:

```sh
python docs/figures/readme/generate.py --check-run outputs/s26_gaussian_ewma
```

## Data provenance

- `ewma-use-case` plots `example_ewma_gaussian` on `example_garch_gaussian_validation` at `alpha = 0.025` across the **499 matched validation origins** (indices `1000–1498`), where all three models are admissible (**12** VaR exceedances, 2.4% vs. nominal 2.5%).
- Coordinates are converted from percent back to signed decimal daily log returns without downsampling or smoothing.
- See [evidence/ewma-trial/03_RESULTS.md](../../../evidence/ewma-trial/03_RESULTS.md) for the full scorecard and [demo/build_demo.py](../../../demo/build_demo.py) for how the embedded data are built.
