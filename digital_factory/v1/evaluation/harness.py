"""The evaluation harness: runs of the agent or a benchmark rule, stored and resumable.

A run is one decider (the agent on a Claude model, or a benchmark rule) on
one plant config and seed, for a set number of ticks. It is stored in its own
folder, `runs/<config>__<who>__seed<k>/`, where `<config>` is the config's
name (not its file) and `<who>` is `agent-<model>`, `rule-<name>`, or
`shadow-<model>-vs-<rule>` for the agent in shadow mode beside a rule:

- `plant.db`: the plant's history and the decision log, started fresh,
- `result.json`: what was run, how far it got, its operational metrics, for
  the agent its tokens, cost, and whether compaction happened, in closed-loop
  control the ticks the fallback rule ran, in shadow mode the comparison of
  the agent's decisions with the rule's, and for every run the commit
  measured and when the run finished.

A run whose `result.json` exists is done: it is skipped, never repeated,
even if the config file has changed since.

The agent runs in closed-loop control, as the autopilot of the command line
does (`agent/autopilot.py`): one turn per tick, each started by the standing
message, with the default fallback rule running each tick whose turn failed
or was refused. If the autopilot stops early (the fallback rule ran three
ticks in a row, a factory that can do nothing more, or the budget guard), the
plant goes on ticking with no actions to the last tick, so its costs accrue
as they do for a rule.

In shadow mode (`shadow.py`) a rule, the driver, runs the plant every tick
while the agent decides on a copy of it, each turn started by the shadow
standing message. A turn that fails or is refused is recorded and the agent
goes on; it stops after three such turns in a row, as closed-loop control
does. If the agent stops early, the driver carries on to the last tick. The
plant's metrics are the driver's.

A run on Claude is billed. It needs `paid`, the budget guard must allow it,
and its cost goes to the ledger however the run ends.

A run longer than the config's demand (a demand file ends at its last row)
fails at start, before anything is written or billed.
"""

import json
import os
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from digital_factory.v1.agent.autopilot import (
    DEFAULT_FALLBACK,
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
    fallback_rule,
)
from digital_factory.v1.agent.control import (
    AgentEvent,
    FactoryAgent,
    load_system_instruction,
    make_claude,
)
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.agent.usage import totals
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.evaluation import budget
from digital_factory.v1.evaluation.metrics import compute
from digital_factory.v1.evaluation.runner import run_policy
from digital_factory.v1.evaluation.shadow import ShadowPlant, compare, run_shadow
from digital_factory.v1.plant.config import PlantConfig
from digital_factory.v1.plant.demand import demand_source
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.policies.rules import POLICIES

RUNS_DIR = Path("runs")
RESULT_FILE = "result.json"
DB_FILE = "plant.db"
# Where git is asked which commit is measured: the repository of this package.
PACKAGE_DIR = Path(__file__).resolve().parent

PAID_REFUSAL = (
    "An agent run calls the Claude API, which is billed. Add --paid to allow it: "
    f"the budget guard then checks each run against the ${budget.CEILING:.2f} ceiling first."
)
INTERRUPTED = "the run was interrupted"


@dataclass(frozen=True)
class RunSpec:
    """What every decider of a comparison shares: the plant config, the seed and the ticks."""

    config: PlantConfig
    seed: int
    ticks: int

    def folder(self, runs_dir: Path, who: str) -> Path:
        return runs_dir / f"{self.config.name}__{who}__seed{self.seed}"

    def check(self) -> None:
        """Raise DemandError, saying why, if the config's demand ends before the run would."""
        demand_source(self.config, self.seed).check_run(0, self.ticks)


@dataclass(frozen=True)
class Result:
    """A finished run, as `result.json` holds it."""

    config: str  # the config's name
    seed: int
    who: str
    model: str | None
    paid: bool
    ticks: int  # the ticks the plant ran
    ticks_completed: int  # the ticks the decider ran (for the agent, its completed turns)
    fallback_ticks: int  # the ticks the fallback rule ran for the agent's failed turns
    complete: bool  # the decider, or for a failed turn the fallback rule, ran every tick
    stop_reason: str | None
    metrics: dict[str, Any]
    tokens: dict[str, int]
    cost: float
    compaction: bool  # the conversation was summarized: the token count may be low
    driver: str | None = None  # in shadow mode, the rule that ran the plant
    comparison: dict[str, Any] | None = None  # in shadow mode, `shadow.compare` of the run
    fallback: str | None = None  # in closed-loop control, the agent's fallback rule


@dataclass(frozen=True)
class AgentSpec:
    """Who decides in an agent run: Claude `model`, in closed-loop control, or in shadow mode
    while the rule `driver` (a name in POLICIES) runs the plant.

    `llm` is a stand-in for Claude, such as the tests' scripted model, and makes
    the run free. Without it the run calls Claude, which needs `paid`.
    """

    model: str
    driver: str | None = None
    paid: bool = False
    llm: Any = None

    @property
    def who(self) -> str:
        if self.driver is None:
            return f"agent-{self.model}"
        return f"shadow-{self.model}-vs-{self.driver}"


@dataclass(frozen=True)
class Outcome:
    """A run's result, and whether it was skipped because it was done before."""

    result: dict[str, Any]
    skipped: bool


@dataclass
class Progress:
    """How far the agent got in a run.

    A run is complete once it ended with nothing stopping it, every tick run
    by the agent or, for a turn that failed, by the fallback rule.
    """

    ticks_completed: int = 0  # the agent's completed turns
    fallback_ticks: int = 0
    stop_reason: str | None = None
    compaction: bool = False
    ended: bool = False  # False while running, and after an exception or Ctrl+C

    def complete(self, ticks: int) -> bool:
        ran = self.ticks_completed + self.fallback_ticks
        return self.ended and self.stop_reason is None and ran == ticks


def run_rule(spec: RunSpec, rule: str, runs_dir: Path = RUNS_DIR) -> Outcome:
    """Run the benchmark rule `rule` (a name in POLICIES), unless that run is done."""
    spec.check()
    who = f"rule-{rule}"
    folder = spec.folder(runs_dir, who)
    if (done := _finished(folder)) is not None:
        return Outcome(done, skipped=True)
    plant, db = _new_plant(spec, folder)
    run_policy(plant, POLICIES[rule], spec.ticks, DecisionLog(db))
    result = Result(
        config=spec.config.name,
        seed=spec.seed,
        who=who,
        model=None,
        paid=False,
        ticks=spec.ticks,
        ticks_completed=spec.ticks,
        fallback_ticks=0,
        complete=True,
        stop_reason=None,
        metrics=asdict(compute(db)),
        tokens=totals(()),
        cost=0.0,
        compaction=False,
    )
    return Outcome(_save(folder, result), skipped=False)


def run_agent(
    spec: RunSpec,
    model: str,
    runs_dir: Path = RUNS_DIR,
    paid: bool = False,
    llm: Any = None,
) -> Outcome:
    """Run the agent on Claude `model` in closed-loop control, unless that run is done.

    With `llm`, a stand-in for Claude such as the tests' scripted model, the
    run is free: no budget check, no ledger line, zero cost. Without it the
    run calls Claude: it raises `budget.Refused` unless `paid` is set and the
    budget guard allows it, and its cost goes to the ledger in `runs_dir`
    whatever happens.
    """
    return _run_agent(spec, AgentSpec(model, paid=paid, llm=llm), runs_dir)


def run_agent_in_shadow(
    spec: RunSpec,
    model: str,
    driver: str,
    runs_dir: Path = RUNS_DIR,
    paid: bool = False,
    llm: Any = None,
) -> Outcome:
    """Run the agent on Claude `model` in shadow mode beside the rule `driver`, unless done.

    The rule (a name in POLICIES) runs the plant; the agent decides every tick
    on a copy of it (`shadow.run_shadow`). `result.json` also holds the driver
    and the comparison of their decisions (`shadow.compare`). `llm` and `paid`
    work as for `run_agent`, under the same budget guard.
    """
    return _run_agent(spec, AgentSpec(model, driver, paid, llm), runs_dir)


@dataclass
class TurnWatch:
    """Watches an agent run after each tick: notes how far it got and says when it must stop.

    `loop` is the run's closed-loop control, None in shadow mode.
    """

    agent: FactoryAgent
    ticks: int
    guard: budget.RunGuard | None  # None for a free run
    loop: ClosedLoop | None = None
    progress: Progress = field(default_factory=Progress)

    def __call__(self, step: int, events: list[AgentEvent]) -> str | None:
        """Why the run must stop after tick `step`, given the agent's events in it, or None.

        The stop rule of closed-loop control (the fallback rule ran three ticks
        in a row, or the plant can do nothing more) or, in shadow mode, the
        autopilot's for a plant that can do nothing more (`run_shadow` itself
        stops the agent after three failed turns in a row); then the budget
        guard.
        """
        progress, loop = self.progress, self.loop
        progress.compaction = progress.compaction or any(e.kind == "compaction" for e in events)
        if loop is None:
            progress.ticks_completed = _shadow_turns(self.agent)
            reason = self.agent.autopilot_stop_reason(events)
        else:
            progress.ticks_completed = loop.agent_ticks
            progress.fallback_ticks = loop.fallback_ticks
            reason = closed_loop_stop_reason(self.agent, loop, events)
        if reason is None and self.guard is not None and step < self.ticks:
            reason = self.guard.stop_reason(self.agent.usage)
        progress.stop_reason = reason
        return reason


def _shadow_turns(agent: FactoryAgent) -> int:
    """The agent's completed turns in shadow mode: each marked its turn on its ShadowPlant over."""
    plant = agent.tools.plant
    return plant.turns_over if isinstance(plant, ShadowPlant) else 0


def _run_agent(spec: RunSpec, agent_spec: AgentSpec, runs_dir: Path) -> Outcome:
    """An agent run, in closed-loop control or in shadow mode, unless it is done."""
    spec.check()
    folder = spec.folder(runs_dir, agent_spec.who)
    if (done := _finished(folder)) is not None:
        return Outcome(done, skipped=True)
    ledger = runs_dir / budget.LEDGER_PATH.name
    llm, guard = _chat_model(agent_spec, spec.ticks, ledger)
    plant, db = _new_plant(spec, folder)
    decisions = DecisionLog(db)
    controlled = plant if agent_spec.driver is None else ShadowPlant(plant)
    instruction = load_system_instruction(controlled)
    agent = FactoryAgent(PlantTools(controlled), instruction, llm=llm, decisions=decisions)
    loop = ClosedLoop(session_id=str(uuid.uuid4())) if agent_spec.driver is None else None
    watch = TurnWatch(agent, spec.ticks, guard, loop)
    try:
        _drive(watch, agent_spec.driver, decisions)
    finally:
        if guard is not None:  # what a paid run spent is never missing from the ledger
            budget.record(ledger, _ledger_entry(folder, guard, watch))
    while plant.snapshot().tick < spec.ticks:
        plant.tick()  # the rest of a closed-loop run, with no actions
    return Outcome(_save(folder, _agent_result(spec, agent_spec, watch, db)), skipped=False)


def _chat_model(
    agent_spec: AgentSpec, ticks: int, ledger: Path
) -> tuple[Any, budget.RunGuard | None]:
    """The run's chat model and budget guard: a stand-in runs free, with no guard; Claude
    needs `paid` and the guard's leave (`budget.check` raises `budget.Refused`)."""
    if agent_spec.llm is not None:
        return agent_spec.llm, None
    if not agent_spec.paid:
        raise budget.Refused(PAID_REFUSAL)
    guard = budget.check(agent_spec.model, ticks, ledger)
    return make_claude(agent_spec.model), guard


def _drive(watch: TurnWatch, driver: str | None, decisions: DecisionLog) -> None:
    """The run's ticks: closed-loop control, or shadow mode beside the rule `driver`."""
    if watch.loop is not None:
        _closed_loop(watch, watch.loop)
    else:
        reason = run_shadow(watch.agent, POLICIES[driver], watch.ticks, decisions, stop=watch)
        watch.progress.stop_reason = reason  # it may be shadow mode's own: failed turns
    watch.progress.ended = True


def _closed_loop(watch: TurnWatch, loop: ClosedLoop) -> None:
    """Closed-loop control for up to the run's ticks, one autopilot turn per tick, with the
    default fallback rule running the tick of a turn that failed."""
    fallback = fallback_rule(DEFAULT_FALLBACK)
    for step in range(1, watch.ticks + 1):
        events = list(closed_loop_tick(watch.agent, step, watch.ticks, fallback, loop))
        if watch(step, events):
            break


def _agent_result(spec: RunSpec, agent_spec: AgentSpec, watch: TurnWatch, db: str) -> Result:
    agent, guard, progress = watch.agent, watch.guard, watch.progress
    return Result(
        config=spec.config.name,
        seed=spec.seed,
        who=agent_spec.who,
        model=agent_spec.model,
        paid=guard is not None,
        ticks=spec.ticks,
        ticks_completed=progress.ticks_completed,
        fallback_ticks=progress.fallback_ticks,
        complete=progress.complete(spec.ticks),
        stop_reason=progress.stop_reason,
        metrics=asdict(compute(db)),
        tokens=totals(agent.usage),
        cost=budget.cost(agent_spec.model, agent.usage) if guard is not None else 0.0,
        compaction=_compacted(agent, progress),
        driver=agent_spec.driver,
        comparison=None if agent_spec.driver is None else asdict(compare(db)),
        fallback=DEFAULT_FALLBACK if agent_spec.driver is None else None,
    )


def _compacted(agent: FactoryAgent, progress: Progress) -> bool:
    return progress.compaction or any(step.compaction for step in agent.usage)


def _ledger_entry(folder: Path, guard: budget.RunGuard, watch: TurnWatch) -> budget.LedgerEntry:
    agent, progress = watch.agent, watch.progress
    return budget.LedgerEntry(
        run=folder.name,
        model=guard.model,
        ticks=guard.ticks,
        ticks_completed=progress.ticks_completed,
        complete=progress.complete(guard.ticks),
        stop_reason=progress.stop_reason if progress.ended else INTERRUPTED,
        tokens=totals(agent.usage),
        cost=budget.cost(guard.model, agent.usage),
        compaction=_compacted(agent, progress),
    )


def _finished(folder: Path) -> dict[str, Any] | None:
    """The stored result of a run that is done, or None."""
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def _new_plant(spec: RunSpec, folder: Path) -> tuple[EmulatedPlant, str]:
    """A new plant for the run, writing to a new `plant.db` in its folder.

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
    db = str(folder / DB_FILE)
    plant = EmulatedPlant(config=spec.config, seed=spec.seed, history=History(db))
    return plant, db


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
