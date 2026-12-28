"""The budget guard: prices, the spend ledger and the ceiling for paid runs.

Every run on Claude is billed. The guard keeps all paid evaluation, stage 1's
runs included, under a ceiling of $125.00.

There are two kinds of them (`RunKind`): Claude's review of a schedule, a turn
of Claude's for each tick, and the check of the chat, a turn for each message.
What one kind costs says nothing about the other, so each has estimates of its
own.

- Before a paid run, `check` refuses it when the spend so far (the whole
  ledger's total) plus the run's estimate would pass the ceiling, or when its
  model has no price here. Until a complete run of its kind on the model is in
  the ledger, the estimate is the kind's first estimate below, scaled to the
  run's turns; after that, it is the largest cost per turn of such a run,
  times the run's turns, times 1.25.
- During the run, `RunGuard.stop_reason` stops it after a turn once another
  one could take the spend past the ceiling. A run may cost more than its
  estimate: the estimate only decides whether a run may start.
- Before each request of the run, `RunGuard.check_request` refuses it once it
  could take the spend past the ceiling, so a turn of many requests can't
  either. What it could cost is the run's costliest request so far plus the
  longest reply the agent allows (`full_reply_cost`).
- Every paid run adds one line to the ledger, `runs/ledger.jsonl`, however
  it ends, with its kind, its tokens by type, its cost and `"stage": 3`. A
  line without a stage is stage 1's, and one without a kind is a review's.
- While a paid run goes on, the line it would leave is in `open-run.json`
  beside the ledger, brought up to date before each request and after each
  turn. A run ends by adding its line and deleting that file (`close_run`). If
  the process is killed first, the file stays, and no paid run may start
  before `settle` enters it in the ledger. As it refuses a second run beside
  one that is going on too, the spend a run starts from doesn't change under
  it.

The ledger counts in three stages. Stage 1 is the paid runs of the project's
first version, on other plants. Stage 2 is the runs of Claude's review of the
schedule at every tick, and stage 3 is every run since Claude became the
operator in the chat. Stage 1's cost still counts under the ceiling, but no
estimate uses it.

What the ledger can't show is a request that failed, or whose reply broke off
on the way: the final usage report never comes, though the API may bill it. A
reply that breaks off has reported its input as it started, and the ledger
leaves that out too. The client also sends a request again, up to twice, when
it fails on the way. A line's `failed_turns` says how many turns failed.

Each request is priced on its own, at the prices below, in USD per million
tokens. A request's usage is anything with the token counts of
`agent/usage.py`'s `RequestUsage` (the `Usage` protocol below).
"""

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from digital_factory.agent.claude import MAX_OUTPUT_TOKENS

CEILING = 125.00
# The ledger of this repository, wherever the command is run from.
LEDGER_PATH = Path(__file__).resolve().parents[2] / "runs" / "ledger.jsonl"
OPEN_RUN_FILE = "open-run.json"  # beside the ledger: the paid run in progress
STAGE = 3  # the stage every new ledger line belongs to
FIRST_STAGE = 1  # the stage of a ledger line that names none


@dataclass(frozen=True)
class RunKind:
    """A kind of paid run, and what one is estimated to cost before any is measured."""

    name: str  # as its ledger lines have it
    turn: str  # what starts each of Claude's turns
    turns: int  # the length of a usual run, which `first_estimates` are for
    first_estimates: Mapping[str, float]  # model -> $


REVIEW = RunKind("review", "tick", 50, {"claude-opus-5-5": 6.00, "claude-haiku-5-5": 0.25})
CHAT = RunKind("chat", "message", 12, {"claude-opus-5-5": 1.50, "claude-haiku-5-5": 0.10})
ESTIMATE_MARGIN = 1.25  # on the largest measured cost per turn

MILLION = 1_000_000
# The table has no price for cache writes kept for 1 hour (the agent keeps them
# for 5 minutes). Should one appear, it is priced at twice the input price,
# what the API charges for them.
ONE_HOUR_WRITE_FACTOR = 2


class Refused(Exception):
    """A run that may not start, with the reason."""


class Usage(Protocol):
    """The tokens of one billed request, as `agent/usage.py`'s `RequestUsage` holds them."""

    @property
    def input(self) -> int: ...  # uncached input
    @property
    def cache_write(self) -> int: ...  # input written to the cache, both lifetimes
    @property
    def cache_read(self) -> int: ...
    @property
    def output(self) -> int: ...
    @property
    def cache_write_1h(self) -> int: ...  # the part of cache_write kept for 1 hour
    @property
    def prompt(self) -> int: ...  # all input tokens, cached or not


@dataclass(frozen=True)
class Prices:
    """USD per million tokens, for prompts of up to `up_to_prompt` tokens (None: any length)."""

    input: float
    cache_write: float  # kept for 5 minutes
    cache_read: float
    output: float
    up_to_prompt: int | None = None


# Checked 2026-12-19 at platform.claude.com/docs/en/about-claude/pricing.
PRICES: dict[str, tuple[Prices, ...]] = {
    "claude-opus-5-5": (Prices(4.00, 5.00, 0.20, 20.00),),
    "claude-haiku-5-5": (
        Prices(0.10, 0.125, 0.01, 0.50, up_to_prompt=100_000),
        Prices(0.50, 0.625, 0.05, 2.50),
    ),
}


def _tiers(model: str) -> tuple[Prices, ...]:
    if model not in PRICES:
        raise Refused(f"{model} has no price in the budget guard, so paid runs on it are refused.")
    return PRICES[model]


def request_cost(model: str, usage: Usage) -> float:
    """The cost in USD of one request (or compaction), at its prompt length's prices."""
    tier = next(
        t for t in _tiers(model) if t.up_to_prompt is None or usage.prompt <= t.up_to_prompt
    )
    per_million = (
        usage.input * tier.input
        + (usage.cache_write - usage.cache_write_1h) * tier.cache_write
        + usage.cache_write_1h * tier.input * ONE_HOUR_WRITE_FACTOR
        + usage.cache_read * tier.cache_read
        + usage.output * tier.output
    )
    return per_million / MILLION


def cost(model: str, usage: Iterable[Usage]) -> float:
    """The cost in USD of many requests, each priced on its own."""
    return sum(request_cost(model, step) for step in usage)


def full_reply_cost(model: str) -> float:
    """The cost in USD of the longest reply the agent allows, at the model's highest price."""
    return MAX_OUTPUT_TOKENS * max(tier.output for tier in _tiers(model)) / MILLION


# --- The ledger: one line per paid run ---------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class LedgerEntry:
    """One paid run, as the ledger records it."""

    run: str  # the run's folder name
    model: str
    ticks: int  # the turns Claude was to have: a review's ticks, or a chat check's messages
    ticks_completed: int  # those it completed
    complete: bool  # Claude had every one of its turns, failed ones included
    stop_reason: str | None
    tokens: dict[str, int]
    cost: float
    compaction: bool  # the conversation was summarized
    failed_turns: int = 0  # turns that failed or were refused: a failed request isn't counted
    kind: str = REVIEW.name
    stage: int = STAGE
    time: str = field(default_factory=_now)


def read_ledger(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    """The ledger's entries, oldest first; none if it doesn't exist yet."""
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def record(path: Path, entry: LedgerEntry) -> None:
    """Add a paid run to the ledger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(asdict(entry)) + "\n")


def open_run_path(ledger: Path = LEDGER_PATH) -> Path:
    """The file that holds the paid run in progress, beside the ledger."""
    return ledger.with_name(OPEN_RUN_FILE)


def open_run(ledger: Path, entry: LedgerEntry) -> None:
    """Note a paid run that is about to start, as `entry`: the line it leaves if it is killed.

    Raises `Refused` when another one is noted, so two never run at once.
    """
    ledger.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open_run_path(ledger).open("x") as f:
            f.write(json.dumps(asdict(entry)) + "\n")
    except FileExistsError:
        raise Refused(_open_run_refusal(ledger)) from None


def update_open_run(ledger: Path, entry: LedgerEntry) -> None:
    """Replace the note of the paid run in progress, whole or not at all."""
    path = open_run_path(ledger)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(asdict(entry)) + "\n")
    os.replace(partial, path)


def close_run(ledger: Path, entry: LedgerEntry) -> None:
    """End a paid run: add its line to the ledger, then delete its note."""
    record(ledger, entry)
    open_run_path(ledger).unlink(missing_ok=True)


def read_open_run(ledger: Path = LEDGER_PATH) -> dict[str, Any] | None:
    """The paid run in progress, or one that was killed, as last noted; None if there is none."""
    path = open_run_path(ledger)
    return json.loads(path.read_text()) if path.exists() else None


def settle(ledger: Path = LEDGER_PATH) -> dict[str, Any] | None:
    """Enter a killed paid run in the ledger as it was last noted, and return its line; None if
    there is none. Only for a run whose process is gone."""
    entry = read_open_run(ledger)
    if entry is not None:
        with ledger.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        open_run_path(ledger).unlink()
    return entry


def _open_run_refusal(ledger: Path) -> str:
    return (
        "another paid run is going on, or was killed before its cost reached the ledger: "
        f"{open_run_path(ledger)} holds it. If no paid run is going on, enter it in the ledger "
        "with the budget command's --settle, then try again."
    )


def stage_of(entry: Mapping[str, Any]) -> int:
    """The stage a ledger line belongs to: stage 1's lines name none."""
    return entry.get("stage", FIRST_STAGE)


def spent(entries: Iterable[Mapping[str, Any]]) -> float:
    """The ledger's total: what all paid runs cost, in every stage."""
    return sum(entry["cost"] for entry in entries)


def spent_by_stage(entries: Iterable[Mapping[str, Any]]) -> dict[int, tuple[float, int]]:
    """Each stage's spend and number of paid runs, by stage, those without one included."""
    by_stage = {stage: (0.0, 0) for stage in range(FIRST_STAGE, STAGE + 1)}
    for entry in entries:
        total, runs = by_stage[stage_of(entry)]
        by_stage[stage_of(entry)] = (total + entry["cost"], runs + 1)
    return by_stage


def measured_cost_per_turn(
    model: str, entries: Iterable[Mapping[str, Any]], kind: RunKind = REVIEW
) -> float | None:
    """The largest cost per turn of a complete run of this kind on `model`; None before one
    exists. Stage 1's runs don't count.

    Per turn Claude completed: a failed turn's cost may be missing, and would
    make the turns look cheaper than they are.
    """
    per_turn = [
        entry["cost"] / entry["ticks_completed"]
        for entry in entries
        if stage_of(entry) > FIRST_STAGE
        and entry.get("kind", REVIEW.name) == kind.name
        and entry["model"] == model
        and entry["complete"]
        and entry["ticks_completed"] > 0
    ]
    return max(per_turn) if per_turn else None


def estimate(
    model: str, turns: int, entries: Iterable[Mapping[str, Any]], kind: RunKind = REVIEW
) -> float:
    """The estimated cost in USD of a run of this kind and this many turns on `model`, given the
    ledger."""
    per_turn = measured_cost_per_turn(model, entries, kind)
    if per_turn is not None:
        return per_turn * turns * ESTIMATE_MARGIN
    if model not in kind.first_estimates:
        raise Refused(f"{model} has no first estimate in the budget guard.")
    return kind.first_estimates[model] * turns / kind.turns


# --- The guard ----------------------------------------------------------------------


@dataclass
class RunGuard:
    """Watches the cost of a paid run in progress."""

    model: str
    estimate: float
    spent_before: float  # the ledger's total when the run started
    turns: int
    kind: RunKind = REVIEW
    cost: float = 0.0  # the run's cost at the last check
    costliest_turn: float = 0.0

    def stop_reason(self, usage: Sequence[Usage]) -> str | None:
        """Why the run must stop, given all its usage so far, or None. Call it after every turn."""
        now = cost(self.model, usage)
        self.costliest_turn = max(self.costliest_turn, now - self.cost)
        self.cost = now
        next_turn = max(
            self.estimate / self.turns, self.costliest_turn, self._next_request_cost(usage)
        )
        if self.spent_before + now + next_turn > CEILING:
            return f"another {self.kind.turn} could take the spend past the ${CEILING:.2f} ceiling"
        return None

    def check_request(self, usage: Sequence[Usage]) -> None:
        """Raise `Refused` if another request could take the spend past the ceiling. Call it
        before every request, with all the usage so far."""
        if self.spent_before + cost(self.model, usage) + self._next_request_cost(usage) > CEILING:
            raise Refused(f"another request could take the spend past the ${CEILING:.2f} ceiling")

    def _next_request_cost(self, usage: Sequence[Usage]) -> float:
        """What another request could cost: as much as the run's costliest so far, for its input,
        and the longest reply, which may be far longer than any before it."""
        costliest = max((request_cost(self.model, step) for step in usage), default=0.0)
        return costliest + full_reply_cost(self.model)


def check(model: str, turns: int, ledger: Path = LEDGER_PATH, kind: RunKind = REVIEW) -> RunGuard:
    """The guard for a paid run of this kind and this many turns on `model`, if the budget allows
    the run.

    Raises `Refused` when the model has no price, when another paid run is
    going on or was killed (`open-run.json`), or when the spend so far plus
    the run's estimate would pass the ceiling.
    """
    _tiers(model)
    if open_run_path(ledger).exists():
        raise Refused(_open_run_refusal(ledger))
    entries = read_ledger(ledger)
    so_far, run_estimate = spent(entries), estimate(model, turns, entries, kind)
    if so_far + run_estimate > CEILING:
        raise Refused(
            f"${so_far:.2f} of the ${CEILING:.2f} budget is spent, and this run's estimate of "
            f"${run_estimate:.2f} would pass it."
        )
    return RunGuard(model, run_estimate, so_far, turns, kind)
