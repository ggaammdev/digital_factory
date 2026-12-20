"""The evaluation harness: runs of the agent or a benchmark rule, stored and resumable.

A run is one decider (the agent on a Claude model, or a benchmark rule) on
one plant config and seed, for a set number of ticks. It is stored in its own
folder, `runs/<config>__<who>__seed<k>/`, where `<config>` is the config's
name (not its file) and `<who>` is `agent-<model>` or `rule-<name>`:

- `plant.db`: the plant's history and the decision log, started fresh,
- `result.json`: what was run, how far it got, its operational metrics, and
  for the agent its tokens, cost, and whether compaction happened.

A run whose `result.json` exists is done: it is skipped, never repeated,
even if the config file has changed since.

The agent runs in closed-loop control, as the autopilot of the command line
does: one turn per tick, each started by the standing message. If the
autopilot stops early (a failed or refused turn, a factory that can do
nothing more, or the budget guard), the plant goes on ticking with no actions
to the last tick, so its costs accrue as they do for a rule.

A run on Claude is billed. It needs `paid`, the budget guard must allow it,
and its cost goes to the ledger however the run ends.

A run longer than the config's demand (a demand file ends at its last row)
fails at start, before anything is written or billed.
"""

import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from digital_factory.agent.control import (
    FactoryAgent,
    autopilot_message_id,
    autopilot_prompt,
    load_system_instruction,
    make_claude,
)
from digital_factory.agent.tools import PlantTools
from digital_factory.agent.usage import totals
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation import budget
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.runner import run_policy
from digital_factory.plant.config import PlantConfig
from digital_factory.plant.demand import demand_source
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.rules import POLICIES

RUNS_DIR = Path("runs")
RESULT_FILE = "result.json"
DB_FILE = "plant.db"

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
    ticks_completed: int  # the ticks the decider ran
    complete: bool  # the decider ran every tick, and nothing stopped it
    stop_reason: str | None
    metrics: dict[str, Any]
    tokens: dict[str, int]
    cost: float
    compaction: bool  # the conversation was summarized: the token count may be low


@dataclass(frozen=True)
class Outcome:
    """A run's result, and whether it was skipped because it was done before."""

    result: dict[str, Any]
    skipped: bool


@dataclass
class Progress:
    """How far the agent got in a run."""

    ticks_completed: int = 0
    stop_reason: str | None = None
    compaction: bool = False
    ended: bool = False  # False while running, and after an exception or Ctrl+C

    def complete(self, ticks: int) -> bool:
        return self.ended and self.stop_reason is None and self.ticks_completed == ticks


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
    spec.check()
    who = f"agent-{model}"
    folder = spec.folder(runs_dir, who)
    if (done := _finished(folder)) is not None:
        return Outcome(done, skipped=True)
    ledger, guard = runs_dir / budget.LEDGER_PATH.name, None
    if llm is None:
        if not paid:
            raise budget.Refused(PAID_REFUSAL)
        guard = budget.check(model, spec.ticks, ledger)
        llm = make_claude(model)
    plant, db = _new_plant(spec, folder)
    instruction = load_system_instruction(plant.rules_text())
    agent = FactoryAgent(PlantTools(plant), instruction, llm=llm, decisions=DecisionLog(db))
    progress = Progress()
    try:
        _closed_loop(agent, spec.ticks, guard, progress)
    finally:
        if guard is not None:  # what a paid run spent is never missing from the ledger
            budget.record(ledger, _ledger_entry(folder, guard, agent, progress))
    while plant.snapshot().tick < spec.ticks:
        plant.tick()  # the rest of the run, with no actions
    result = Result(
        config=spec.config.name,
        seed=spec.seed,
        who=who,
        model=model,
        paid=guard is not None,
        ticks=spec.ticks,
        ticks_completed=progress.ticks_completed,
        complete=progress.complete(spec.ticks),
        stop_reason=progress.stop_reason,
        metrics=asdict(compute(db)),
        tokens=totals(agent.usage),
        cost=budget.cost(model, agent.usage) if guard is not None else 0.0,
        compaction=_compacted(agent, progress),
    )
    return Outcome(_save(folder, result), skipped=False)


def _closed_loop(
    agent: FactoryAgent, ticks: int, guard: budget.RunGuard | None, progress: Progress
) -> None:
    """Closed-loop control for up to `ticks` ticks, one autopilot turn per tick."""
    session_id = str(uuid.uuid4())
    for step in range(1, ticks + 1):
        events = list(
            agent.stream_message(
                autopilot_prompt(step, ticks),
                session_id=session_id,
                message_id=autopilot_message_id(),
            )
        )
        progress.ticks_completed = agent.tools.plant.snapshot().tick
        progress.compaction = progress.compaction or any(e.kind == "compaction" for e in events)
        reason = agent.autopilot_stop_reason(events)
        if reason is None and guard is not None and step < ticks:
            reason = guard.stop_reason(agent.usage)
        if reason:
            progress.stop_reason = reason
            # A failed turn's actions may have been applied: record them.
            error = next((e.text for e in events if e.kind == "error"), reason)
            agent.record_unfinished_turn(f"The turn failed: {error}", session_id=session_id)
            break
    progress.ended = True


def _compacted(agent: FactoryAgent, progress: Progress) -> bool:
    return progress.compaction or any(step.compaction for step in agent.usage)


def _ledger_entry(
    folder: Path, guard: budget.RunGuard, agent: FactoryAgent, progress: Progress
) -> budget.LedgerEntry:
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
    """Write `result.json` whole, or not at all, and return what it holds."""
    data = asdict(result)
    partial = folder / f"{RESULT_FILE}.partial"
    partial.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(partial, folder / RESULT_FILE)
    return data
