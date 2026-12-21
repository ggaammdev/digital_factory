"""The evaluation harness: runs of the planners, stored and resumable.

A run is one decider on one plant config and seed, for a set number of
ticks. Here the decider is a planner running the plant alone, as a benchmark.
A run is stored in its own folder, `runs/<config>__<who>__seed<k>/`, where
`<config>` is the config's name (not its file) and `<who>` is
`planner-<name>`:

- `plant.db`: the plant's history and the decision log, started fresh,
- `result.json`: what was run, how far it got, its operational metrics
  (`metrics.py`), and the commit measured and when the run finished.

A run in which a write to the history failed is stored with `complete`
false and a `stop_reason` saying how many writes failed: its history has
gaps, so its metrics can't be trusted.

A run whose `result.json` exists is done: it is skipped, never repeated,
even if the config file has changed since. Because the folder's name doesn't
say how many ticks the run lasted, a skip first checks that the stored run is
the one asked for (the same config, seed, decider and ticks), and raises
`MismatchedRun`, naming the folder, when it isn't.

A folder without `result.json` holds an interrupted run: its files are moved
into `interrupted-<n>/` and the run starts afresh.

A run longer than the config's orders (an order history ends at its last
tick) fails at start, before anything is written.
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import PlantConfig
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import Planner

RUNS_DIR = Path("runs")
RESULT_FILE = "result.json"
DB_FILE = "plant.db"
# Where git is asked which commit is measured: the repository of this package.
PACKAGE_DIR = Path(__file__).resolve().parent
# What a stored result must share with the run asked for, for the run to be skipped.
SAME_RUN_KEYS = ("config", "seed", "who", "ticks")


class MismatchedRun(Exception):
    """A run folder whose stored result is of another run than the one asked for."""


@dataclass(frozen=True)
class RunSpec:
    """What every decider of a comparison shares: the plant config, the seed and the ticks."""

    config: PlantConfig
    seed: int
    ticks: int

    def folder(self, runs_dir: Path, who: str) -> Path:
        """The run's folder in `runs_dir` for the decider `who`."""
        return runs_dir / f"{self.config.name}__{who}__seed{self.seed}"

    def check(self) -> None:
        """Raise OrderError (a ValueError), saying why, if the orders end before the run would."""
        EmulatedPlant(self.config, self.seed).check_run(self.ticks)


@dataclass(frozen=True)
class Result:
    """A finished run, as `result.json` holds it (with the commit and time added)."""

    config: str  # the config's name
    seed: int
    who: str
    model: str | None  # the Claude model; None for a planner alone
    planner: str
    paid: bool
    ticks: int  # the ticks the plant ran
    ticks_completed: int  # the ticks the decider ran
    complete: bool  # the decider ran every tick and every write to the history succeeded
    stop_reason: str | None
    metrics: dict[str, Any]
    tokens: dict[str, int] | None  # None for a planner alone
    cost: float


@dataclass(frozen=True)
class Outcome:
    """A run's result, and whether it was skipped because it was done before."""

    result: dict[str, Any]
    skipped: bool


def run_planner_run(spec: RunSpec, planner: Planner, runs_dir: Path = RUNS_DIR) -> Outcome:
    """Run `planner` alone on the plant of `spec`, unless that run is done.

    The run is free. Raises `MismatchedRun` when the run's folder holds the
    result of another run, and OrderError when the orders end too soon.
    """
    spec.check()
    who = f"planner-{planner.name}"
    folder = spec.folder(runs_dir, who)
    if (done := _finished(folder, spec, who)) is not None:
        return Outcome(done, skipped=True)
    plant, history = _new_plant(spec, folder)
    run_planner(plant, planner, spec.ticks, DecisionLog(history.db_path))
    gaps = _history_gaps(history)
    result = Result(
        config=spec.config.name,
        seed=spec.seed,
        who=who,
        model=None,
        planner=planner.name,
        paid=False,
        ticks=spec.ticks,
        ticks_completed=spec.ticks,
        complete=gaps is None,
        stop_reason=gaps,
        metrics=compute(history.db_path).as_dict(),
        tokens=None,
        cost=0.0,
    )
    return Outcome(_save(folder, result), skipped=False)


def _finished(folder: Path, spec: RunSpec, who: str) -> dict[str, Any] | None:
    """The stored result of the run, if it is done, or None.

    Raises `MismatchedRun` when the folder's result is of another run.
    """
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    with path.open() as f:
        stored = json.load(f)
    wanted = {"config": spec.config.name, "seed": spec.seed, "who": who, "ticks": spec.ticks}
    differ = [key for key in SAME_RUN_KEYS if stored.get(key) != wanted[key]]
    if differ:
        found = ", ".join(f"{key} {stored.get(key)!r} (asked: {wanted[key]!r})" for key in differ)
        raise MismatchedRun(
            f"{folder} holds the result of another run: {found}. Move that folder out of the "
            "runs folder, or use another --runs-dir, to run this one."
        )
    return stored


def _history_gaps(history: History) -> str | None:
    """Why the run's stored history is incomplete, or None if every write to it succeeded."""
    if history.failed_writes == 0:
        return None
    writes = "write" if history.failed_writes == 1 else "writes"
    return (
        f"{history.failed_writes} history {writes} failed, so the stored history has gaps "
        "and the metrics can't be trusted"
    )


def _new_plant(spec: RunSpec, folder: Path) -> tuple[EmulatedPlant, History]:
    """A new plant for the run, writing to a new history, `plant.db`, in its folder.

    The files of an interrupted earlier attempt are moved into
    `interrupted-<n>/`, so nothing of it mixes into the new run.
    """
    folder.mkdir(parents=True, exist_ok=True)
    leftovers = sorted(folder.glob(f"{DB_FILE}*"))
    if leftovers:
        n = 1
        while (folder / f"interrupted-{n}").exists():
            n += 1
        (folder / f"interrupted-{n}").mkdir()
        for path in leftovers:
            path.rename(folder / f"interrupted-{n}" / path.name)
    history = History(str(folder / DB_FILE))
    plant = EmulatedPlant(config=spec.config, seed=spec.seed, history=history)
    return plant, history


def _save(folder: Path, result: Result) -> dict[str, Any]:
    """Write `result.json` whole, or not at all, and return what it holds.

    Besides the result it holds what was measured, and when: the commit
    checked out (None if git can't tell), whether tracked files had changes
    not committed, and the time (UTC) the run finished.
    """
    data = {**asdict(result), **_provenance()}
    partial = folder / f"{RESULT_FILE}.partial"
    partial.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(partial, folder / RESULT_FILE)
    return data


def _provenance() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {
        "commit": commit,
        "uncommitted_changes": None if changes is None else changes != "",
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _git(*args: str) -> str | None:
    """What a git command prints in this package's repository, stripped; None if it fails."""
    try:
        done = subprocess.run(
            ["git", *args], cwd=PACKAGE_DIR, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None
