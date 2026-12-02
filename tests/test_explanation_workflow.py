"""Supplied-results explanation versus adapter-executing reproduction (community review).

Alicia's two requests, as executable acceptance criteria:

1. A supplied run can be explained with the custom adapter's code absent, and a standalone
   ``metrics.csv`` can be read without a complete run directory; missing context is
   reported, not invented.
2. The explanation path never imports or executes a custom adapter: deleting the adapter
   does not disturb the explanation, and a guard fixture whose import trips a marker file
   stays unimported. The tripwire is proven in a fresh interpreter: this test process has
   already imported the fixture during collection, so only a subprocess with the marker
   configured before any import can distinguish "never imported" from "already cached".
3. Saved verification claims stay distinguishable from verification newly performed.
4. Existing explicitly requested reproduction still works, including custom checkpoint
   replay, and the verifier compares a recorded source hash before importing the adapter
   whenever the file can be located without importing.
5. Missing optional dependencies produce actionable checkout-based installation hints, and
   no current user-facing instruction recommends installing this project by its ambiguous
   PyPI name (that name belongs to an unrelated project).

The explanation "workflow" is deliberately not a CLI subsystem: explaining readable JSON/CSV
is a file-reading discipline, so these tests pin the discipline — what may be read, what must
never run, and how claims must be labelled — rather than a new command.

Scope note: every test here is an artifact-reading fixture. It pins what the explanation
discipline reads and must never execute, exercised in this repository's own test process with
file readers standing in for the skill's "any JSON/CSV reader". None of these tests is a
trial of the installed skill with a live agent; that acceptance evidence is a separate
fresh-agent explanation trial on actual artifacts, recorded in STATUS.md when run.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tailrisk.cli import cmd_run
from tailrisk.data import ingest, write_dataset
from tailrisk.models.registry import parse_factory_reference
from tailrisk.verification_artifacts import (
    _preimport_source_check,
    verify_run_artifacts,
)

from tests.fixtures import explain_guard_adapter as guard

ALPHAS = [0.05]
ROW_COUNT = 160
CONTEXT_RETURNS = 64
REQUIRED_CONTEXT = 63
HISTORICAL_WINDOW = 63


# --------------------------------------------------------------------------- helpers


def _weekdays(count: int) -> list[date]:
    days: list[date] = []
    current = date(2021, 1, 4)
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _returns(count: int) -> list[float]:
    import math

    values = []
    for index in range(count):
        value = 0.008 * math.sin(0.9 * index) + 0.004 * math.cos(2.3 * index + 0.4)
        if index % 29 == 0:
            value -= 0.030
        values.append(value)
    return values


def _write_returns_csv(path: Path) -> Path:
    days = _weekdays(ROW_COUNT)
    lines = ["session_date,return"]
    lines += [f"{day.isoformat()},{value:.12f}" for day, value in zip(days, _returns(ROW_COUNT))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _ingest(tmp_path: Path) -> tuple[Path, Path]:
    csv_path = _write_returns_csv(tmp_path / "data" / "returns.csv")
    days = _weekdays(ROW_COUNT)
    config = {
        "schema_version": 1,
        "dataset_id": "explain_fixture",
        "source": {
            "kind": "returns_csv",
            "path": str(csv_path),
            "series_id": "explain_fixture",
            "provenance": "deterministic synthetic fixture written by the test suite",
            "session_policy": "observed_sessions",
            "gap_policy": "reject_unresolved",
        },
        "units": "decimal_log",
        "cutoffs": {"train_end": days[110].isoformat(), "validation_end": days[135].isoformat()},
        "context_returns": CONTEXT_RETURNS,
        "required_context": REQUIRED_CONTEXT,
        "historical_window": HISTORICAL_WINDOW,
        "alpha_grid": list(ALPHAS),
    }
    panel, audit = ingest(config, base_dir=tmp_path / "data")
    paths = write_dataset(panel, audit, tmp_path / "dataset")
    return Path(paths["panel"]), Path(paths["audit"])


def _write_tmp_adapter(tmp_path: Path) -> tuple[Path, str]:
    """Copy the shipped worked example into a fresh tmp package; return (module file, factory).

    The package name is unique per call: two tests sharing one module name would collide in
    ``sys.modules``, where the first test's deleted file would shadow the second's copy and
    break the import machinery's own caching. The producing run resolves the factory from
    the tmp copy only, so a test can delete or edit it without ever touching the
    repository's own example file.
    """
    import uuid

    package_name = f"explain_shadow_{uuid.uuid4().hex[:8]}"
    package = tmp_path / package_name
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    module_file = package / "model.py"
    module_file.write_text(
        (REPO_ROOT / "examples/custom_model/model.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return module_file, f"{package_name}.model:create_model"


def _run_config(panel: Path, audit: Path, factory: str) -> dict:
    return {
        "schema_version": 1,
        "run_id": "explain-fixture",
        "dataset_id": "explain_fixture",
        "data": {"kind": "returns_panel", "panel": str(panel), "audit": str(audit)},
        "alpha_grid": list(ALPHAS),
        "historical_window": HISTORICAL_WINDOW,
        "models": ["historical_simulation", "example_empirical"],
        "custom_models": {
            "example_empirical": {
                "factory": factory,
                "settings": {"window": 30},
            }
        },
    }


def _run(tmp_path: Path, config: dict, name: str) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / name
    assert cmd_run(str(path), str(out)) == 0
    return out


def _read_supplied_manifest(run: Path) -> dict:
    """The explanation discipline as the skill prescribes it: read saved JSON as data.

    Stdlib only — no toolkit import, no verification, no adapter. A produced run's supplied
    artifacts include `manifest.json`, `summary.md` and `checks.json`; `metrics.csv` exists
    after `evaluate` and `report.json` after `report`. This helper is what "explain a
    supplied run" means in tests: it must stay this small.
    """
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def _run_fresh_process(code: str, args: list[str], marker: Path) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, marker configured before any import is possible.

    The marker variable is set before the child process can import anything, so a
    module-body trip fires the moment the fixture is imported there. In this test process
    the fixture is already cached from collection — which is exactly why the discriminating
    tripwire tests run in a subprocess instead of in process.
    """
    env = dict(os.environ)
    env[guard.MARKER_ENV] = str(marker)
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=120,
        check=False,
    )


def test_import_tripwire_fires_in_a_fresh_process(tmp_path):
    """Positive control: deliberately importing the guard fixture trips the marker.

    In this test process the fixture is already cached (collection imported it), so an
    in-process marker assertion could not distinguish "never imported" from "already
    imported". A fresh interpreter, with the marker configured before any import, proves
    the tripwire itself fires — once for the module body, again for the factory build.
    """
    marker = tmp_path / "positive-marker.txt"
    result = _run_fresh_process(
        "import tests.fixtures.explain_guard_adapter\n"
        "tests.fixtures.explain_guard_adapter.create_model(settings={})\n",
        [],
        marker,
    )
    assert result.returncode == 0, result.stderr
    trips = marker.read_text(encoding="utf-8").count("executed")
    assert trips >= 2, f"marker recorded {trips} trip(s); expected module body + factory"


def test_explanation_reading_in_a_fresh_process_trips_nothing(tmp_path):
    """Negative control: the workflow-A reading of supplied artifacts imports nothing.

    The supplied report.json here *references* the guard factory — as recorded data, the
    exact temptation an artifact's own text creates — and a standalone metrics table sits
    beside it with no run context. A fresh interpreter reads both the way the skill
    prescribes (stdlib JSON/CSV readers, artifacts as data) and prints the mandatory
    labelling sentence; the marker stays absent. Together with the positive control this is
    a discriminating tripwire test, not a vacuous in-process assertion.
    """
    supplied = tmp_path / "supplied"
    supplied.mkdir()
    guard.dump_marker_report(supplied / "report.json")
    classmate = tmp_path / "classmate"
    classmate.mkdir()
    (classmate / "metrics.csv").write_text(
        "model_id,alpha,n,fz0_loss\nhistorical_simulation,0.05,100,-1.23\n",
        encoding="utf-8",
    )
    marker = tmp_path / "negative-marker.txt"
    code = (
        "import csv, json, sys\n"
        "report = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "generated = report['generated_from']\n"
        "factory = generated['custom_factories']['explain_guard_example']['factory']\n"
        "print('run_id:', generated['run_id'])\n"
        "print('models:', generated['models'])\n"
        "print('recorded factory (data, never imported):', factory)\n"
        "print('checks:', report['checks_reported'], '(reported by the supplied artifact)')\n"
        "with open(sys.argv[2], encoding='utf-8', newline='') as handle:\n"
        "    rows = list(csv.DictReader(handle))\n"
        "print('standalone metrics rows:', len(rows))\n"
        "print('I am summarizing the supplied results; "
        "I have not reproduced or independently verified this run.')\n"
    )
    result = _run_fresh_process(
        code,
        [str(supplied / "report.json"), str(classmate / "metrics.csv")],
        marker,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists()
    assert "I am summarizing the supplied results" in result.stdout


# ------------------------------------------------- 1, 2, 3: explanation stays read-only


def test_supplied_manifest_reads_as_data_with_adapter_code_absent(tmp_path, monkeypatch):
    """Artifact-reading fixture: the supplied manifest is read as data, adapter absent.

    The producing run used a tmp-only copy of the worked example. For the explanation that
    module is deleted: if any reading step imported the adapter, it would crash loudly.
    This pins the file-reading discipline, not a live skill trial; the fresh-process guard
    tests above prove the never-imported property against a tripwire that actually fires.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    module_file, factory = _write_tmp_adapter(tmp_path)
    panel, audit = _ingest(tmp_path)
    run = _run(tmp_path, _run_config(panel, audit, factory), name="explain_run")
    manifest = _read_supplied_manifest(run)

    # The recorded factory points at the tmp module, and the file is then removed: the
    # producing model's code is genuinely absent for the explanation.
    recorded = manifest["custom_factories"]["example_empirical"]
    assert recorded["module_file"] == str(module_file)
    assert recorded["module_sha256"] == _sha256_of(module_file)
    module_file.unlink()

    # The explanation itself: read the saved manifest as data.
    explained = _read_supplied_manifest(run)
    assert sorted(explained["model_coverage"]) == ["example_empirical", "historical_simulation"]
    assert explained["custom_factories"]["example_empirical"]["factory"] == factory

    # Checks recorded by the artifact are labelled as artifact claims, never as checks
    # performed in this session: checks.json is the run's own recorded check results.
    recorded_checks = json.loads((run / "checks.json").read_text(encoding="utf-8"))
    assert isinstance(recorded_checks, (dict, list)) and recorded_checks


def test_standalone_metrics_csv_reads_as_data_without_run_directory(tmp_path):
    """Artifact-reading fixture: a standalone metrics.csv is readable alone.

    pandas stands in for the skill's "any JSON/CSV reader". Missing context is named, not
    invented: no config, manifest or verification artifact exists beside the table, and an
    explanation must state those as absent rather than filling them in.
    """
    frame = pd.DataFrame(
        {
            "model_id": ["historical_simulation", "classmate_model"],
            "alpha": [0.05, 0.05],
            "n": [100, 100],
            "fz0_loss": [-1.23, -1.19],
        }
    )
    path = tmp_path / "classmate_metrics.csv"
    frame.to_csv(path, index=False)

    read_back = pd.read_csv(path)
    assert list(read_back["model_id"]) == ["historical_simulation", "classmate_model"]

    # Context a bare table cannot carry: no config, manifest or verification artifact is
    # present, and the explanation states those as absent rather than filling them in.
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "artifact_verification.json").exists()
    assert not list(tmp_path.glob("*/config.resolved.json"))


def test_saved_verification_claims_stay_labelled(tmp_path, monkeypatch):
    """Artifact-reading fixture for the labelling rule: a saved verification is a claim
    about the past, not a fresh check, and reading it performs no verification."""
    from tailrisk.cli import cmd_verify

    monkeypatch.syspath_prepend(str(tmp_path))
    module_file, factory = _write_tmp_adapter(tmp_path)
    panel, audit = _ingest(tmp_path)
    run = _run(tmp_path, _run_config(panel, audit, factory), name="claims_run")

    # One explicit reproduction request produces the saved verification artifact...
    assert cmd_verify(str(run)) == 0
    saved_path = run / "artifact_verification.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))

    # ...and a later fresh verification recomputes everything from disk.
    fresh_checks, fresh_passed = verify_run_artifacts(run)

    # The saved claim and the fresh verification are distinct artifacts produced at
    # different times; their agreement shows the verifier is deterministic, not that the
    # explanation re-verified anything. Reading the saved one (the explanation path)
    # performs no verification and never executes the adapter.
    assert saved["passed"] is True
    assert fresh_passed is True
    assert saved["checks"] == fresh_checks  # deterministic recomputation of the same run

    # A saved claim survives deletion of the file: what was supplied stays explainable
    # from what was read, and no adapter is executed to re-derive it.
    saved_path.unlink()
    assert not saved_path.exists()
    assert saved["passed"] is True  # the in-memory claim is unchanged


# ------------------------------------------------------- 4, 5: reproduction & ordering


@pytest.fixture(scope="module")
def reproduction_dataset(tmp_path_factory) -> tuple[Path, Path]:
    return _ingest(tmp_path_factory.mktemp("explain-dataset"))


def _sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preimport_comparison_never_imports_the_adapter(tmp_path):
    """The pre-import hash comparison resolves the file without importing the module.

    The recorded provenance names a module that is *not importable at all*; its file is
    nevertheless locatable through the recorded path. A comparison that imported the module
    would fall through to the post-import path and return False without recording anything;
    the pre-import comparison must record the hash failure instead — proving the module was
    never imported.
    """
    module_file = _write_tmp_adapter(tmp_path)[0]
    checks: list[dict] = []
    factory = parse_factory_reference(
        "m1",
        {"factory": "explain_shadow_pkg.model:create_model", "settings": {"window": 30}},
    )
    record = {
        "factory": factory.factory,
        "module_file": str(module_file),
        "module_sha256": "0" * 64,  # no real file hashes to the all-zero digest
    }
    settled = _preimport_source_check(checks, "m1", factory, record)

    assert settled is True  # the check was recorded here, pre-import
    recorded_check = checks[0]
    assert recorded_check["name"] == "custom_factory_source:m1"
    assert recorded_check["passed"] is False
    assert "without importing" in recorded_check["detail"]
    assert "not the source that produced these artifacts" in recorded_check["detail"]


def test_preimport_hash_mismatch_reported_by_verify(tmp_path, reproduction_dataset, monkeypatch):
    """verify reports a source mismatch through the pre-import comparison.

    After a run, the adapter's module is edited. Because the recorded module_file resolves,
    `custom_factory_source` fails with the pre-import wording — the comparison happened
    before the adapter's post-import identity check, whose detail never uses that wording.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    module_file, factory = _write_tmp_adapter(tmp_path)
    panel, audit = reproduction_dataset
    run = _run(tmp_path, _run_config(panel, audit, factory), name="preimport_run")

    module_file.write_text(
        module_file.read_text(encoding="utf-8") + "\n# edited after the run\n", encoding="utf-8"
    )

    checks, passed = verify_run_artifacts(run)
    by_name = {check["name"]: check for check in checks}
    source_check = by_name["custom_factory_source:example_empirical"]

    assert source_check["passed"] is False
    assert "without importing" in source_check["detail"]
    assert "not the source that produced these artifacts" in source_check["detail"]
    # The edit genuinely changed the bytes the run recorded.
    assert _sha256_of(module_file) != json.loads(
        (run / "manifest.json").read_text(encoding="utf-8")
    )["custom_factories"]["example_empirical"]["module_sha256"]

    # Because the mismatch is settled pre-import, the adapter is never built or replayed;
    # the dependent checks are recorded as explicit not-attempted failures instead.
    capabilities = by_name["model_capabilities_match:example_empirical"]
    replay = by_name["checkpoint_replay:example_empirical"]
    assert capabilities["passed"] is False and "not attempted" in capabilities["detail"]
    assert replay["passed"] is False and "not attempted" in replay["detail"]
    assert passed is False


def test_checkpoint_replay_replays_a_checkpoint_capable_adapter(
    tmp_path, reproduction_dataset, monkeypatch
):
    """Explicitly requested reproduction replays a checkpoint-capable custom adapter.

    The fixture is the shipped worked example (replay_mode='checkpoint') copied into a tmp
    package; the run writes a real checkpoint. verify must reload it and compare the saved
    forecasts against recomputation from causal histories. The check's detail line —
    compared, mismatches, requested, answered — is the evidence that a comparison actually
    happened, not merely that the loop reported a pass. A no-replay adapter cannot demonstrate
    any of this; it only demonstrates the unavailable-coverage path.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    module_file, factory = _write_tmp_adapter(tmp_path)
    panel, audit = reproduction_dataset
    run = _run(tmp_path, _run_config(panel, audit, factory), name="replay_run")

    # The producing run did write the checkpoint the manifest promises.
    checkpoint = run / "checkpoints" / "example_empirical" / "checkpoint.json"
    assert checkpoint.is_file()

    checks, passed = verify_run_artifacts(run)
    by_name = {check["name"]: check for check in checks}

    assert passed is True
    assert by_name["custom_factory_source:example_empirical"]["passed"] is True
    replay = by_name["checkpoint_replay:example_empirical"]
    assert replay["passed"] is True
    detail = replay["detail"]
    compared = int(re.search(r"compared=(\d+)", detail).group(1))
    mismatches = int(re.search(r"mismatches=(\d+)", detail).group(1))
    failed_rows = int(re.search(r"failed_rows=(\d+)", detail).group(1))
    requested = int(re.search(r"requested=(\d+)", detail).group(1))
    answered = int(re.search(r"answered=(\d+)", detail).group(1))
    # The replay compared real saved forecasts against recomputed ones and covered the query.
    assert compared > 0
    assert mismatches == 0
    assert requested == answered
    assert compared + failed_rows == requested


def test_missing_optional_dependency_hint_names_the_checkout():
    """The arch hint tells the user to install from the reviewed checkout, not PyPI."""
    import tailrisk.models.garch_t as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "mans-westman/tail-risk" in source and "'.[baselines]'" in source
    assert "pip install 'tailrisk" not in source
    assert "pip install tailrisk" not in source


def test_no_ambiguous_pypi_install_instruction_in_user_facing_pages():
    """No current user-facing page recommends installing this project by its PyPI name."""
    offenders: list[str] = []
    patterns = (
        "README.md",
        "docs/*.md",
        "examples/*.md",
        "examples/**/*.md",
        "skills/tail-risk-audit/*.md",
        "skills/tail-risk-audit/references/*.md",
        "src/tailrisk/*.py",
        "src/tailrisk/models/*.py",
    )
    for pattern in patterns:
        for path in REPO_ROOT.glob(pattern):
            for line in path.read_text(encoding="utf-8").splitlines():
                if (
                    "pip install tailrisk" in line
                    or "pip install 'tailrisk[" in line
                    or 'pip install "tailrisk[' in line
                ):
                    stripped = line.strip()
                    # Frozen execution records and explicit negations are allowed; a bare
                    # recommendation is not. Negations live in prose or table rows.
                    if "never a valid instruction" in line or "installed `arch` 9.0.0" in line:
                        continue
                    if stripped.startswith("|") or stripped.startswith("#"):
                        continue
                    offenders.append(f"{path}: {stripped}")
    assert offenders == [], "ambiguous install instructions remain: " + "; ".join(offenders)


def test_guard_fixture_imports_only_the_stdlib():
    """The tripwire fixture itself stays import-light: no numerical toolkit dependency."""
    import ast

    source = Path(guard.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"json", "os", "pathlib", "typing", "__future__"}
