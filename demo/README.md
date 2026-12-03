# Interactive visual overview

**[Open in browser](https://mans-westman.github.io/tail-risk/demo/)** (via GitHub Pages), or open [`index.html`](index.html) locally in any modern browser — no server, build step, or network access required, as all data and figures are embedded in the file.

## What is inside

1. **Tail regimes** — Normal, Student-t, and extreme-t densities rescaled to the same 2.5% VaR (−2%) while Expected Shortfall shifts from −2.39% to −2.74% to −6.07%.
2. **Workflow** — interactive walkthrough of the `run → verify → evaluate → report` pipeline, causal input boundary, FZ0 scoring, and verification categories.
3. **EWMA integration example** — matched validation scorecard (`n = 499`, `alpha = 0.025`) and interactive plots from the worked EWMA comparison ([results](../evidence/ewma-trial/03_RESULTS.md)).

## Controls

- `Space` / `→` / `Page Down` (and `←` / `Page Up`): step through slides and workflow stages.
- `1`, `2`, `3`: jump directly to a slide. Click any workflow stage to focus it.
- `R`: cycle tail regimes on slide 1. `P`: cycle plots on slide 3.
- `F`: full screen. `?`: keyboard shortcuts. `Esc`: close a dialog.

## Rebuilding embedded data

`demo/build_demo.py` refreshes the embedded `<script id="evidence">` JSON from a local EWMA run (standard library only; never fits or scores models):

```sh
python -m tailrisk run      --config configs/examples/gaussian_ewma.json --output outputs/s26_gaussian_ewma
python -m tailrisk verify   --run outputs/s26_gaussian_ewma
python -m tailrisk evaluate --run outputs/s26_gaussian_ewma
python3 demo/build_demo.py
```
