"""The evaluation harness: runs of the planners and of Claude's review, stored and resumable.

A run is one decider on one plant config and seed, for a set number of
ticks: a planner running the plant alone, as a benchmark, or Claude reviewing
a planner's schedule, in closed-loop control or in shadow mode. A run is
stored in its own folder, `runs/<config>__<who>__seed<k>/`, where `<config>`
is the config's name (not its file) and `<who>` is `planner-<name>`,
`agent-<model>-with-<planner>` or `shadow-<model>-vs-<planner>`:

- `plant.db`: the plant's history and the decision log, started fresh,
- `result.json`: what was run, how far it got, its operational metrics
  (`metrics.py`), the commit measured and when the run finished; for a run on
  Claude also its tokens and cost, its failed turns, and how Claude changed
  the planner's schedule (`shadow.compare`).

A run is `complete` when its decider had a turn at every tick and everything
was stored. If not, `stop_reason` says why: the decider stopped early, or a
write to `plant.db` failed, so that its history has gaps and its metrics
can't be trusted.

In closed-loop control a failed turn's tick is run with the planner's
schedule, so it is counted in `failed_turns` and the run goes on. The run
stops, and the plant with it, when three turns in a row fail, when the plant
can do nothing more, or when the budget guard says so; a paid run also stops
once a write to `plant.db` has failed. In shadow mode those stop Claude alone:
the planner runs the plant to the last tick, and the metrics are the
planner's. What would stop a run after its last tick stops nothing, so the run
is complete. So is one whose last turn the budget guard broke off: that turn
is one of its `failed_turns`.

A run whose `result.json` exists is done: it is skipped, never repeated and
never paid for twice, complete or not, even if the config file has changed
since. Because the folder's name doesn't say how many ticks the run lasted, a
skip first checks that the stored run is the one asked for (the same config,
seed, decider and ticks, and as `paid`), and raises `MismatchedRun`, naming
the folder, when it isn't.

A paid run in which Claude answered no request, because the login had expired
say, measured nothing: it raises `Unanswered`, and no `result.json` is written.

A folder without `result.json` holds an interrupted run, or one that Claude
never answered: its files are moved into `interrupted-<n>/` and the run starts
afresh.

A run longer than the config's orders (an order history ends at its last
tick) fails at start, before anything is written or billed.

A run on Claude is billed. It needs `paid`, and then the budget guard
(`budget.py`) decides whether it may start, watches it, and enters its cost
in the ledger however it ends. A stand-in for Claude, such as the tests'
scripted model, runs free without `paid`.
"""

import json
import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from digital_factory.agent.autopilot import (
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
)
from digital_factory.agent.claude import is_stand_in, make_claude
from digital_factory.agent.control import FactoryAgent
from digital_factory.agent.usage import totals
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation import budget
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.runner import run_planner
from digital_factory.evaluation.shadow import ShadowPlant, compare, run_shadow
from digital_factory.plant.config import PlantConfig, plural
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import Planner, PlannerSettings

# This repository's, so that a run done before is found wherever the command is run from.
RUNS_DIR = budget.LEDGER_PATH.parent
RESULT_FILE = "result.json"
DB_FILE = "plant.db"
DEFAULT_TICKS = 50  # how long a run is unless asked otherwise, and every run the report takes
# Where git is asked which commit is measured: the repository of this package.
PACKAGE_DIR = Path(__file__).resolve().parent
# What a stored result must share with the run asked for, for the run to be skipped.
SAME_RUN_KEYS = ("config", "seed", "who", "ticks", "paid")

PAID_REFUSAL = (
    "a run on Claude calls the Claude API, which is billed. Add --paid to allow it: the budget "
    f"guard then checks each run against the ${budget.CEILING:.2f} ceiling first."
)
REHEARSAL_REFUSAL = (
    "a paid run rehearsed on a stand-in for Claude costs nothing, so it may not enter the real "
    "ledger: give it a runs folder of its own."
)
STAND_IN_REFUSAL = (
    "`llm` is for a stand-in for Claude. A run on Claude itself is asked for with `paid` and the "
    "model's name, so that the budget guard knows what it is paying for."
)
# How a paid run ended, in its ledger line, when it didn't get to its end.
INTERRUPTED = "the run was interrupted"
KILLED = "the run was killed: a request it was making isn't counted"
UNREPORTED = "the API didn't report all the tokens it used, so what the run costs can't be known"
# Why a run whose history or decision log misses a row is incomplete.
GAPS = "a history write failed, so the stored history has gaps and the metrics can't be trusted"

logger = logging.getLogger(__name__)


class MismatchedRun(Exception):
    """A run folder whose stored result is of another run than the one asked for."""


class Unanswered(Exception):
    """A paid run in which Claude answered no request, with the reason: it has no result."""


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
    """A finished run, as `result.json` holds it (with the commit and time added).

    A planner's run has these fields, a run on Claude those of `ReviewResult`.
    """

    config: str  # the config's name
    seed: int
    who: str
    model: str | None  # the Claude model; None for a planner alone
    planner: str
    paid: bool
    ticks: int  # the ticks asked for
    ticks_completed: int  # the ticks the decider ran: for Claude, the turns it completed
    complete: bool  # the decider had every tick, and every write to `plant.db` succeeded
    stop_reason: str | None
    metrics: dict[str, Any]
    tokens: dict[str, int] | None  # `agent.usage.totals`; None for a planner alone
    cost: float  # $; 0 for a free run


@dataclass(frozen=True)
class ReviewResult(Result):
    """A finished run on Claude, as `result.json` holds it."""

    failed_turns: int  # ticks whose turn failed or was refused: the planner's schedule stood
    compaction: bool  # a turn grew so long that the API summarized it
    driver: str | None  # in shadow mode, the planner that ran the plant; None in closed loop
    comparison: dict[str, Any]  # `shadow.compare`: how Claude changed the planner's schedule


@dataclass(frozen=True)
class Outcome:
    """A run's result, and whether it was skipped because it was done before."""

    result: dict[str, Any]
    skipped: bool


def run_planner_run(spec: RunSpec, planner: Planner, runs_dir: Path = RUNS_DIR) -> Outcome:
    """Run `planner` alone on the plant of `spec`, unless that run is done.

    The run is free. Raises `MismatchedRun` when the run's folder holds the
    result of another run, OrderError when the orders end too soon, and
    `budget.Refused` when the run's history can't be written.
    """
    spec.check()
    who = f"planner-{planner.name}"
    folder = spec.folder(runs_dir, who)
    if (done := _finished(folder, spec, who, paid=False)) is not None:
        return Outcome(done, skipped=True)
    code = _code_measured()
    plant, history, decisions = _new_plant(spec, folder)
    run_planner(plant, planner, spec.ticks, decisions)
    gaps = _history_gaps(history, decisions)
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
    return Outcome(_save(folder, result, code), skipped=False)


# --- Runs on Claude ---


@dataclass(frozen=True)
class Reviewer:
    """Who decides in a run on Claude: `model` reviews the schedule of `planner`, in
    closed-loop control or, with `shadow`, while the planner runs the plant alone.

    `llm` is a stand-in for Claude; without one the run calls Claude itself.
    """

    model: str
    planner: Planner
    paid: bool
    llm: Any
    shadow: bool = False

    @property
    def who(self) -> str:
        if self.shadow:
            return f"shadow-{self.model}-vs-{self.planner.name}"
        return f"agent-{self.model}-with-{self.planner.name}"

    def ledger(self, runs_dir: Path) -> Path:
        """The ledger of a paid run: this repository's for whatever calls Claude itself, since the
        ceiling is counted over that one, and the runs folder's for a stand-in.

        Raises `budget.Refused` if the run could call Claude outside the budget
        guard, or a stand-in write to the real ledger.
        """
        if self.llm is None:
            if not self.paid:
                raise budget.Refused(PAID_REFUSAL)
            return budget.LEDGER_PATH
        if not is_stand_in(self.llm):
            raise budget.Refused(STAND_IN_REFUSAL)
        ledger = runs_dir / budget.LEDGER_PATH.name
        if self.paid and ledger.resolve() == budget.LEDGER_PATH.resolve():
            raise budget.Refused(REHEARSAL_REFUSAL)
        return ledger


@dataclass
class ReviewRun:
    """A run on Claude as it goes: how far it got, what it cost, and why it stopped.

    Called with the run's loop after each tick but the last, it says why the
    run must stop there, or None. In a paid run `guard` watches the cost, and
    `open-run.json` beside `ledger` holds the line the run leaves if it is
    killed.
    """

    name: str  # its folder's
    agent: FactoryAgent
    ticks: int
    guard: budget.RunGuard | None  # None for a free run
    ledger: Path
    history: History  # the plant's: its decision log is the agent's
    loop: ClosedLoop = field(default_factory=ClosedLoop)
    stop_reason: str | None = INTERRUPTED  # until it gets to its end; then None if complete

    @property
    def ticks_run(self) -> int:
        """The ticks Claude had a turn at, failed ones included."""
        return self.loop.reviewed_ticks + self.loop.failed_turns

    @property
    def cost(self) -> float:
        """What its requests so far cost in USD, each priced on its own; 0 for a free run."""
        return 0.0 if self.guard is None else budget.cost(self.guard.model, self.agent.usage)

    @property
    def compaction(self) -> bool:
        return any(step.compaction for step in self.agent.usage)

    def __call__(self, loop: ClosedLoop) -> str | None:
        self.loop = loop  # in shadow mode, `run_shadow` made it
        changes = sum(action["ok"] for action in self.agent.tools.turn.actions)
        logger.info(
            "%s: tick %d of %d, %s; $%.2f so far",
            self.name,
            self.ticks_run,
            self.ticks,
            "the turn failed" if loop.failed_in_a_row else plural(changes, "change"),
            self.cost,
        )
        if self.guard is None:
            return None
        budget.update_open_run(self.ledger, self.ledger_entry(KILLED))
        return self.unreported() or self.gaps() or self.guard.stop_reason(self.agent.usage)

    def gaps(self) -> str | None:
        """Why what the run stored is incomplete, or None if every write succeeded."""
        return _history_gaps(self.history, self.agent.decisions)

    def check_answered(self) -> None:
        """Raise `Unanswered` if a paid run ended without a single answer from Claude."""
        if self.guard is None or self.agent.usage or self.agent.unreported_requests:
            return
        error = self.loop.last_turn.events[-2].text  # every turn failed: an "error", a "fallback"
        self.stop_reason = f"Claude answered no request, the last of which failed with: {error}"
        raise Unanswered(f"{self.stop_reason}\nNo result is stored, so the run can be run again.")

    def unreported(self) -> str | None:
        """Why the cost of a paid run can't be known, or None if every reply reported its tokens."""
        return UNREPORTED if self.guard is not None and self.agent.unreported_requests else None

    def before_request(self) -> None:
        """Refuse a paid run's next request if the budget can't take it, or can't tell."""
        if reason := self.unreported():
            raise budget.Refused(reason)
        self.guard.check_request(self.agent.usage)
        budget.update_open_run(self.ledger, self.ledger_entry(KILLED))

    def ledger_entry(self, stop_reason: str | None) -> budget.LedgerEntry:
        """The run's ledger line, as far as it got."""
        return budget.LedgerEntry(
            run=self.name,
            model=self.guard.model,
            ticks=self.ticks,
            ticks_completed=self.loop.reviewed_ticks,
            complete=stop_reason is None,
            stop_reason=stop_reason,
            tokens=totals(self.agent.usage),
            cost=self.cost,
            compaction=self.compaction,
            failed_turns=self.loop.failed_turns,
        )


def run_agent(
    spec: RunSpec,
    model: str,
    planner: Planner,
    runs_dir: Path = RUNS_DIR,
    paid: bool = False,
    llm: Any = None,
) -> Outcome:
    """Run Claude `model` in closed-loop control on `planner`'s schedule, unless that run is done.

    Without `llm` the run calls Claude, and is billed. It raises
    `budget.Refused` before anything is written unless `paid` is set and the
    budget guard allows it, and its cost goes to this repository's ledger,
    whatever `runs_dir` is and however the run ends.

    `llm` is a stand-in for Claude, such as the tests' scripted model; Claude
    itself is refused there. Its run is free: no budget check, no ledger line,
    zero cost. With `paid` it rehearses a paid run: its tokens are priced as
    `model`'s, under the budget guard, with the ledger in `runs_dir`.

    Raises `MismatchedRun` and OrderError as `run_planner_run` does, and
    `Unanswered` when a paid run ends without a single answer from Claude.
    """
    return _run_review(spec, Reviewer(model, planner, paid, llm), runs_dir)


def run_agent_in_shadow(
    spec: RunSpec,
    model: str,
    planner: Planner,
    runs_dir: Path = RUNS_DIR,
    paid: bool = False,
    llm: Any = None,
) -> Outcome:
    """Run Claude `model` in shadow mode beside `planner`, unless that run is done.

    The planner runs the plant, and Claude's changes to its schedule are
    recorded and not applied (`shadow.run_shadow`). `paid` and `llm` work as
    for `run_agent`, under the same budget guard.
    """
    return _run_review(spec, Reviewer(model, planner, paid, llm, shadow=True), runs_dir)


def _run_review(spec: RunSpec, reviewer: Reviewer, runs_dir: Path) -> Outcome:
    """A run on Claude, in closed-loop control or in shadow mode, unless it is done."""
    ledger = reviewer.ledger(runs_dir)
    spec.check()
    folder = spec.folder(runs_dir, reviewer.who)
    if (done := _finished(folder, spec, reviewer.who, reviewer.paid)) is not None:
        return Outcome(done, skipped=True)
    guard = budget.check(reviewer.model, spec.ticks, ledger) if reviewer.paid else None
    code = _code_measured()
    plant, history, decisions = _new_plant(spec, folder)
    agent = _reviewing_agent(reviewer, plant, decisions)
    run = ReviewRun(folder.name, agent, spec.ticks, guard, ledger, history)
    if guard is not None:
        agent.before_request = run.before_request
        budget.open_run(ledger, run.ledger_entry(KILLED))
    # Nothing is asked of Claude before this line, and whatever is asked after it is accounted for.
    try:
        reason = _drive(run, reviewer, decisions)
        run.check_answered()
        reasons = (reason, run.unreported(), run.gaps())
        # A run stopped for its unreported tokens, or its gaps, has that reason twice.
        run.stop_reason = "; ".join(dict.fromkeys(r for r in reasons if r)) or None
        # Stored before the ledger line is: a run that ends in between is never paid for again.
        result = _save(folder, _review_result(spec, reviewer, run, history.db_path), code)
    finally:
        if guard is not None:
            budget.close_run(ledger, run.ledger_entry(run.stop_reason))
    return Outcome(result, skipped=False)


def _reviewing_agent(
    reviewer: Reviewer, plant: EmulatedPlant, decisions: DecisionLog
) -> FactoryAgent:
    """The agent of the run: on the plant, with the planner; or on a shadow of it, without one."""
    settings = PlannerSettings.default(plant.config)
    llm = make_claude(reviewer.model) if reviewer.llm is None else reviewer.llm
    if reviewer.shadow:
        return FactoryAgent(ShadowPlant(plant), None, settings, decisions, llm)
    return FactoryAgent(plant, reviewer.planner, settings, decisions, llm)


def _drive(run: ReviewRun, reviewer: Reviewer, decisions: DecisionLog) -> str | None:
    """The run's ticks. Returns why it stopped with ticks left for Claude, or None."""
    if reviewer.shadow:
        settings = run.agent.tools.settings
        shadow = run_shadow(run.agent, reviewer.planner, settings, run.ticks, decisions, stop=run)
        run.loop, reason = shadow.loop, shadow.stop_reason
    else:
        reason = _closed_loop(run)
    return reason if run.ticks_run < run.ticks else None


def _closed_loop(run: ReviewRun) -> str | None:
    """Closed-loop control for the run's ticks, or until something stops it: returns what."""
    for step in range(1, run.ticks + 1):
        for _ in closed_loop_tick(run.agent, run.loop, step, run.ticks):
            pass  # the turn runs as its events are read
        if step < run.ticks:
            reason = closed_loop_stop_reason(run.agent, run.loop) or run(run.loop)
            if reason is not None:
                return reason
    return None


def _review_result(spec: RunSpec, reviewer: Reviewer, run: ReviewRun, db_path: str) -> ReviewResult:
    return ReviewResult(
        config=spec.config.name,
        seed=spec.seed,
        who=reviewer.who,
        model=reviewer.model,
        planner=reviewer.planner.name,
        paid=reviewer.paid,
        ticks=spec.ticks,
        ticks_completed=run.loop.reviewed_ticks,
        complete=run.stop_reason is None,
        stop_reason=run.stop_reason,
        metrics=compute(db_path).as_dict(),
        tokens=totals(run.agent.usage),
        cost=run.cost,
        failed_turns=run.loop.failed_turns,
        compaction=run.compaction,
        driver=reviewer.planner.name if reviewer.shadow else None,
        comparison=compare(db_path).as_dict(),
    )


# --- Run folders ---


def _finished(folder: Path, spec: RunSpec, who: str, paid: bool) -> dict[str, Any] | None:
    """The stored result of the run, if it is done, or None.

    Raises `MismatchedRun` when the folder's result is of another run.
    """
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    with path.open() as f:
        stored = json.load(f)
    wanted = {"config": spec.config.name, "seed": spec.seed, "who": who, "ticks": spec.ticks}
    wanted["paid"] = paid  # a stand-in's run is no evidence of Claude's
    differ = [key for key in SAME_RUN_KEYS if stored.get(key) != wanted[key]]
    if differ:
        found = ", ".join(f"{key} {stored.get(key)!r} (asked: {wanted[key]!r})" for key in differ)
        raise MismatchedRun(
            f"{folder} holds the result of another run: {found}. Move that folder out of the "
            "runs folder, or use another --runs-dir, to run this one."
        )
    return stored


def _history_gaps(history: History, decisions: DecisionLog) -> str | None:
    """Why what the run stored is incomplete, or None if every write to `plant.db` succeeded."""
    return GAPS if history.failed_writes + decisions.failed_writes else None


def _new_plant(spec: RunSpec, folder: Path) -> tuple[EmulatedPlant, History, DecisionLog]:
    """A new plant for the run, writing to a new history and decision log, `plant.db`, in its
    folder.

    The files of an interrupted earlier attempt are moved into
    `interrupted-<n>/`, so nothing of it mixes into the new run. Raises
    `budget.Refused` if the plant couldn't write its first row: the metrics
    can't be computed without it.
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
    if history.failed_writes:
        raise budget.Refused(
            f"the run wasn't started: its history, {history.db_path}, can't be written."
        )
    return plant, history, DecisionLog(history.db_path)


def _save(folder: Path, result: Result, code: dict[str, Any]) -> dict[str, Any]:
    """Write `result.json` whole, or not at all, and return what it holds.

    Besides the result it holds what was measured (`code`, which
    `_code_measured` gave when the run started) and the time (UTC) the run
    finished.
    """
    finished_at = datetime.now(UTC).isoformat(timespec="seconds")
    data = {**asdict(result), **code, "finished_at": finished_at}
    partial = folder / f"{RESULT_FILE}.partial"
    partial.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(partial, folder / RESULT_FILE)
    return data


def _code_measured() -> dict[str, Any]:
    """The commit checked out (None if git can't tell), and whether tracked files had changes
    not committed. A run on Claude takes a while, so ask before it, not after."""
    commit = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {
        "commit": commit,
        "uncommitted_changes": None if changes is None else changes != "",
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
