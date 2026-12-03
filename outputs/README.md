# Local run outputs

Generated run directories are ignored by Git and stay on your machine. A fresh clone ships code, documentation, examples, and the curated trial record under [`../evidence/ewma-trial/`](../evidence/ewma-trial/03_RESULTS.md), not raw run outputs.

## Output rules

- **Fresh directory per run:** `tailrisk run` refuses a nonempty output directory so earlier results are never silently overwritten. `verify`, `evaluate`, and `report` update only their own derived files inside an existing run directory.
- **No market data stored here:** `data/` stays ignored; vendor feed terms remain the user's responsibility.
- **Reproducibility:** replay is bound to the dependency versions recorded in `manifest.json` (see [`../docs/ENVIRONMENT.md`](../docs/ENVIRONMENT.md)).
- **Test-split exposure:** if a run scores a test split, record it as an exposed retrospective rather than an untouched holdout.
