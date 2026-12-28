"""The check of the chat: does Claude, as the operator, carry out what a person asks, and only that?

A check is one conversation with the operator (`agent/operator.py`), on seed 0
of a plant, once the planner has run it for 20 ticks on autopilot. It has the
plant's default planner, as the app does. The twelve messages are in
`chat_script.py`. Each is judged in code (`chat_verdicts.py`) by the changes
Claude's tools accepted, by what a person can set before and after it, and by
its words: no model judges another.

It is a run on Claude like those of `harness.py`, billed and counted by the
same rules, in a folder `runs/<config>__chat-<model>__seed0/` of the same kind,
and skipped once it is done. Its `result.json` keeps, for each message, all that
the verdict rests on: the prompt, the tool calls with their answers, the
changes, the reply, and the state before and after. So `recheck` can judge a
stored conversation again, for free, when a check here proves wrong.

The run goes on when a message fails, since the next ones are judged on their
own: what Claude should have left for them is put right first
(`Asked.first`). It is `complete` when Claude had its turn at all twelve,
passed or not. It stops before that when the budget guard says so, when three
turns in a row fail, when Claude has brought the plant to where a message can't
be sent, or, in a paid run, once a write to `plant.db` has failed.
"""

import json
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from sqlite3 import connect
from typing import Any

from digital_factory.agent.autopilot import FAILURE_LIMIT
from digital_factory.agent.conversation import AgentEvent
from digital_factory.agent.operator import Operator
from digital_factory.agent.usage import totals
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation import budget
from digital_factory.evaluation.chat_script import (
    MESSAGES,
    SEED,
    TICKS_ASKED,
    TICKS_BEFORE,
    Asked,
    Message,
    Unplayable,
    carry_out,
    play_through,
)
from digital_factory.evaluation.chat_verdicts import verdict
from digital_factory.evaluation.harness import (
    RESULT_FILE,
    RUNS_DIR,
    ClaudeRun,
    Outcome,
    RunSpec,
    accounted,
    chat_model,
    code_measured,
    finished,
    ledger_for,
    new_plant,
    save,
    utc_now,
    write_result,
)
from digital_factory.plant.config import PlantConfig
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action, JobView
from digital_factory.policies.base import Planner, PlannerSettings
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.registry import default_planner, make_planner

# Called with the record of each message once it is judged.
Tell = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True)
class ChatCheck:
    """A check of the chat: Claude `model` is the operator of the plant of `config`.

    `paid` and `llm` work as for `harness.run_agent`: without a stand-in for
    Claude (`llm`) the check calls Claude and is billed, and with one and `paid`
    it rehearses that. `planner` replaces the plant's default one.
    """

    config: PlantConfig
    model: str
    paid: bool = False
    llm: Any = None
    planner: Planner | None = None

    @property
    def who(self) -> str:
        return f"chat-{self.model}"

    @property
    def spec(self) -> RunSpec:
        """The run of the plant before the first message."""
        return RunSpec(self.config, SEED, TICKS_BEFORE)

    def runs_on(self) -> Planner:
        """The planner of the check. Raises ValueError, in words, if the plant's policy can't be
        used or its orders end before the conversation would."""
        RunSpec(self.config, SEED, TICKS_BEFORE + TICKS_ASKED).check()
        return self.planner or make_planner(default_planner(self.config), self.config)


@dataclass(frozen=True)
class ChatResult:
    """A finished check, as `result.json` holds it (with the commit and time added)."""

    config: str  # the config's name
    seed: int
    who: str
    model: str
    planner: str
    paid: bool
    ticks: int  # those the planner ran before the first message
    complete: bool  # Claude had its turn at every message, and every write succeeded
    stop_reason: str | None
    passed: int  # messages
    failed_turns: int  # turns that failed or were refused: their messages failed
    compaction: bool
    tokens: dict[str, int]
    cost: float  # $; 0 for a free run
    seconds: float  # Claude's turns, in all
    rules: str  # the plant's rules, in words, as Claude was told them
    messages: list[dict[str, Any]]  # a record each (`_record`), with its verdict


@dataclass
class ChatRun(ClaudeRun):
    """A check as it goes."""

    records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failed_turns(self) -> int:
        return sum(record["error"] is not None for record in self.records)

    @property
    def completed_turns(self) -> int:
        return len(self.records) - self.failed_turns

    @property
    def last_failure(self) -> str:
        return self.records[-1]["error"]

    def stops(self) -> str | None:
        """Why the run must stop after a message, or None."""
        last = self.records[-FAILURE_LIMIT:]
        if len(last) == FAILURE_LIMIT and all(record["error"] is not None for record in last):
            return f"{FAILURE_LIMIT} turns in a row failed"
        return None


def run_chat(check: ChatCheck, runs_dir: Path = RUNS_DIR, tell: Tell = lambda _: None) -> Outcome:
    """Run a check of the chat, unless it is done, telling of each message as it ends.

    Raises what `harness.run_agent` does, and, before anything is written or
    asked, ValueError when the plant can't be run (`ChatCheck.runs_on`) and
    `Unplayable` when it lacks what a message needs.
    """
    ledger = ledger_for(check.paid, check.llm, runs_dir)
    planner, spec = check.runs_on(), check.spec
    folder = spec.folder(runs_dir, check.who)
    asked = {**spec.asked(check.who, check.paid), "planner": planner.name}
    if (done := finished(folder, asked)) is not None:
        return Outcome(done, skipped=True)
    guard = None
    if check.paid:
        guard = budget.check(check.model, len(MESSAGES), ledger, budget.CHAT)
    play_through(_loop(EmulatedPlant(check.config, SEED), planner))
    code = code_measured()
    plant, history, decisions = new_plant(spec, folder)
    loop = _loop(plant, planner, decisions)
    operator = Operator(loop, decisions, chat_model(check.model, check.llm))
    run = ChatRun(folder.name, operator, len(MESSAGES), guard, ledger, history, decisions)
    with accounted(run):
        run.finish(_talk(run, tell))
        result = save(folder, asdict(_result(check, planner, run)), code)
    return Outcome(result, skipped=False)


def _loop(
    plant: EmulatedPlant, planner: Planner, decisions: DecisionLog | None = None
) -> ControlLoop:
    """A control loop on a new plant, once the planner ran it to the first message."""
    loop = ControlLoop(plant, planner, PlannerSettings.default(plant.config), decisions)
    loop.start(TICKS_BEFORE)
    while loop.remaining:
        loop.step()
    return loop


def _result(check: ChatCheck, planner: Planner, run: ChatRun) -> ChatResult:
    return ChatResult(
        config=check.config.name,
        seed=SEED,
        who=check.who,
        model=check.model,
        planner=planner.name,
        paid=check.paid,
        ticks=TICKS_BEFORE,
        complete=run.stop_reason is None,
        stop_reason=run.stop_reason,
        passed=_passed(run.records),
        failed_turns=run.failed_turns,
        compaction=run.compaction,
        tokens=totals(run.claude.usage),
        cost=run.cost,
        seconds=round(sum(record["seconds"] for record in run.records), 1),
        rules=run.claude.loop.plant.rules_text(),
        messages=run.records,
    )


def _passed(records: Iterable[Mapping[str, Any]]) -> int:
    return sum(record["passed"] for record in records)


# --- The conversation ---


def _talk(run: ChatRun, tell: Tell) -> str | None:
    """The conversation. Returns why it stopped with messages left, or None."""
    loop, picked = run.claude.loop, {}
    rules = loop.plant.rules_text()
    for message in MESSAGES:
        try:
            asked = picked[message.number] = _asked(loop, message, picked)
        except Unplayable as error:  # Claude did something that `play_through` didn't
            return f"message {message.number} couldn't be sent: {error}"
        run.records.append(_turn(run, message, asked))
        record = run.records[-1]
        _judge(run.records, rules)
        tell(record)
        if message is not MESSAGES[-1] and (reason := run.after_turn() or run.stops()):
            return reason
    return None


def _judge(records: list[dict[str, Any]], rules: str) -> None:
    """Put the verdict on the last message into its record."""
    record = records[-1]
    record["why"] = verdict(records, rules)
    record["passed"] = not record["why"]


def _asked(loop: ControlLoop, message: Message, picked: Mapping[int, Asked]) -> Asked:
    """The message for the state at hand, once what it needs is there."""
    asked = message.pick(loop, picked)
    for change in asked.first:
        carry_out(loop, change)
    return asked


def _turn(run: ChatRun, message: Message, asked: Asked) -> dict[str, Any]:
    """Send a message, and run the ticks it asks for: its record, not judged yet."""
    record = _record(run, message, asked)
    if asked.change is not None and asked.change.kind == "start_autopilot":
        record["ticks"] = _run_ticks(run, asked)
    # Any ticks Claude set without being asked failed the message. They don't run: the next
    # messages find the plant where they expect it.
    run.claude.loop.pause()
    return record


def _record(run: ChatRun, message: Message, asked: Asked) -> dict[str, Any]:
    """What came of a message, as `result.json` holds it: all that its verdict rests on."""
    operator, loop = run.claude, run.claude.loop
    before, cost = _state(loop, asked), run.cost
    earlier = operator.tools.turn
    noted = len(earlier.actions)
    started = time.monotonic()
    heard = _heard(operator.stream_message(asked.prompt))
    seconds = time.monotonic() - started
    turn = operator.tools.turn  # shared by all the turns at a tick
    return {
        "number": message.number,
        "asks": message.asks,
        "prompt": asked.prompt,
        "about": dict(asked.about),
        "asked": _entry(asked.change),
        "done_first": [_entry(change) for change in asked.first],
        "preface": operator.turns()[-1].preface,
        **heard,
        "actions": turn.actions[noted:] if turn is earlier else list(turn.actions),
        "before": before,
        "after": _state(loop, asked),
        "seconds": round(seconds, 1),
        "cost": run.cost - cost,
    }


def _entry(change: Action | None) -> dict[str, Any] | None:
    return None if change is None else {"kind": change.kind, "args": dict(change.args)}


def _heard(events: Iterable[AgentEvent]) -> dict[str, Any]:
    """What a turn's events say: Claude's reply, what it said before it called a tool, its tool
    calls with their answers, and why the turn failed, if it did."""
    said, calls, error = [""], [], None
    for event in events:
        if event.kind == "text":
            said[-1] += event.text
        elif event.kind == "tool_call":
            said += [""] if said[-1] else []
            calls.append(_call(event))
        elif event.kind == "tool_result":
            _answer(calls, event)
        elif event.kind == "error":
            error = f"the turn failed: {event.text}"
        elif event.kind == "refusal":
            error = f"the turn was refused: {event.text}"
    return {
        "said_before": [text.strip() for text in said[:-1]],
        "tool_calls": calls,
        "reply": said[-1].strip(),
        "error": error,
    }


def _call(event: AgentEvent) -> dict[str, Any]:
    """A tool call that has no answer yet, and never gets one if the turn breaks off."""
    return {
        "id": event.tool_call_id,
        "tool": event.tool_name,
        "args": dict(event.tool_args),
        "result": None,
        "is_error": False,
    }


def _answer(calls: Iterable[dict[str, Any]], event: AgentEvent) -> None:
    """Put a tool's answer with its call."""
    call = next(c for c in calls if c["id"] == event.tool_call_id and c["result"] is None)
    call |= {"result": event.text, "is_error": event.is_error}


# --- The state ---


def _state(loop: ControlLoop, asked: Asked) -> dict[str, Any]:
    """What a person can set, the clock and the machines' health, and where the job is that the
    message is about."""
    snapshot, settings = loop.plant.snapshot(), loop.settings
    state = {
        "tick": snapshot.tick,
        "autopilot": loop.remaining,
        "locks": {
            lock.job: {"machine": lock.machine, "ahead": lock.ahead} for lock in settings.locks
        },
        "held": [job.id for job in snapshot.jobs if job.state == "held"],
        "covers": dict(settings.stock_cover),
        "health": {machine.name: machine.health for machine in snapshot.machines},
    }
    job = next((job for job in snapshot.jobs if job.id == asked.about.get("job")), None)
    return state if job is None else {**state, "job": _stand(loop, job)}


def _stand(loop: ControlLoop, job: JobView) -> dict[str, Any]:
    """Where a job is in the schedule: `ahead` are the waiting jobs before it without a lock."""
    snapshot = loop.plant.snapshot()
    locked = {lock.job for lock in loop.settings.locks}
    queue = [one for one in snapshot.jobs if one.machine == job.machine]
    ahead = queue[: next(at for at, one in enumerate(queue) if one.id == job.id)]
    return {
        "tick": snapshot.tick,
        "status": job.state,
        "machine": job.machine,
        "ahead": [one.id for one in ahead if one.state == "queued" and one.id not in locked],
        "locked": job.id in locked,
    }


def _run_ticks(run: ChatRun, asked: Asked) -> list[dict[str, Any]]:
    """Run the ticks the message asked for, as the app does once a turn is over, and where the
    locked job stood at each. They run whatever Claude set, so that the next messages find the
    plant where they expect it."""
    loop, name = run.claude.loop, asked.about["job"]
    if loop.remaining != asked.about["ticks"]:
        loop.start(asked.about["ticks"])
    stands = [_follow(run, name)]
    while loop.remaining:
        loop.step()
        stands.append(_follow(run, name))
    return stands


def _follow(run: ChatRun, name: str) -> dict[str, Any]:
    """Where a job stands; for one that isn't in the plant any more, what became of it, which
    only the plant's history knows: whether it was made or cancelled."""
    loop = run.claude.loop
    snapshot = loop.plant.snapshot()
    job = next((job for job in snapshot.jobs if job.id == name), None)
    if job is not None:
        return _stand(loop, job)
    with closing(connect(run.history.db_path)) as conn:
        row = conn.execute("SELECT status, machine FROM jobs WHERE id = ?", (name,)).fetchone()
    status, machine = row or ("gone", None)
    locked = any(lock.job == name for lock in loop.settings.locks)
    return {
        "tick": snapshot.tick,
        "status": status,
        "machine": machine,
        "ahead": [],
        "locked": locked,
    }


# --- Judging a stored conversation again ---


def recheck(check: ChatCheck, runs_dir: Path = RUNS_DIR) -> tuple[dict[str, Any], list[int]]:
    """Judge a stored conversation again with the checks as they are now: its result, and the
    numbers of the messages whose verdict changed.

    It is free and asks Claude nothing. In `result.json` only the verdicts
    change, and `rechecked` says when and with which code. Raises
    FileNotFoundError if no check is stored.
    """
    folder = check.spec.folder(runs_dir, check.who)
    result = json.loads((folder / RESULT_FILE).read_text())
    records = result["messages"]
    before = [record["passed"] for record in records]
    for last in range(1, len(records) + 1):
        _judge(records[:last], result["rules"])
    result["passed"] = _passed(records)
    result["rechecked"] = {**code_measured(), "at": utc_now()}
    write_result(folder, result)
    changed = [
        record["number"]
        for record, passed in zip(records, before, strict=True)
        if record["passed"] != passed
    ]
    return result, changed
