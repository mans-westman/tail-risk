"""Test fixture: a custom adapter that must never be imported by the explanation path.

Its module body, factory and loader all create a marker file the moment they execute, so
any accidental import or build is loud and checkable. The run side never touches this
adapter; it exists for tests that assert supplied-artifact reading stays free of custom-model
execution.

Deliberately minimal: the adapter is not an estimator under test, it is an execution tripwire.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

MARKER_ENV = "EXPLAIN_NO_IMPORT_MARKER"

_MODEL_ID = "explain_guard_example"


def _marker_path() -> Path:
    return Path(os.environ[MARKER_ENV])


def _trip() -> None:
    """Record that this module's code actually executed."""
    path = _marker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("executed\n")


try:  # any import of this module trips the marker before anything else can run
    _trip()
except KeyError:  # pragma: no cover - imported outside a guarding test
    pass


class ExplainGuardAdapter:  # pragma: no cover - only reached if the module was imported
    def __init__(self, *, settings: Mapping[str, Any] | None = None, seed: int | None = None) -> None:
        _trip()
        self.settings = dict(settings or {})

    def summary(self) -> dict[str, Any]:
        _trip()
        return {"model_id": _MODEL_ID}


def create_model(*, settings: Mapping[str, Any] | None = None, seed: int | None = None):
    _trip()
    return ExplainGuardAdapter(settings=settings, seed=seed)


def load_checkpoint(directory: Any):
    _trip()
    return ExplainGuardAdapter(settings={})


def dump_marker_report(target: Path) -> None:
    """Write a small supplied report referencing the guard factory (as data, not code)."""
    report = {
        "run_id": "explain-guard",
        "generated_from": {
            "run_id": "explain-guard",
            "dataset_id": "explain-guard-fixture",
            "models": ["historical_simulation", _MODEL_ID],
            "alpha_grid": [0.05],
            "model_coverage": {
                _MODEL_ID: {
                    "minimum_history": 63,
                    "replay_mode": "checkpoint",
                    "available_rows": 4,
                }
            },
            "custom_factories": {
                _MODEL_ID: {
                    "factory": "tests.fixtures.explain_guard_adapter:create_model",
                    "module_file": str(Path(__file__).resolve()),
                    "module_sha256": "0" * 64,
                    "declared_dependencies": [],
                    "trust_note": "test fixture; hash value is fixture data, not a real digest",
                }
            },
        },
        "checks_reported": {"passed": 5, "failed": 0, "unavailable": 0, "source": "artifact_verification.json"},
    }
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
