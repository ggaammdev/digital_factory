"""The budget guard: prices, the spend ledger and the ceiling for paid runs.

Every run of Claude's review is billed. The guard keeps all paid evaluation,
stage 1's runs included, under a ceiling of $125.00:

- Before a paid run, `check` refuses it when the spend so far (the whole
  ledger's total) plus the run's estimate would pass the ceiling, or when its
  model has no price here. Until a complete stage-2 run on the model is in
  the ledger, the estimate is the first estimate below, scaled to the run's
  ticks; after that, it is the largest cost per tick of a complete stage-2
  run on the model, times the run's ticks, times 1.25.
- During the run, `RunGuard.stop_reason` stops it after a tick once another
  tick could take the spend past the ceiling. A run may cost more than its
  estimate: the estimate only decides whether a run may start.
- Every paid run adds one line to the ledger, `runs/ledger.jsonl`, however
  it ends, with its tokens by type, its cost and `"stage": 2`. Stage 1's
  lines have no stage and count as stage 1.

Each request is priced on its own, at the prices below, in USD per million
tokens. A request's usage is anything with the token counts of
`agent/usage.py`'s `RequestUsage` (the `Usage` protocol below).
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

CEILING = 125.00
LEDGER_PATH = Path("runs") / "ledger.jsonl"
STAGE = 2  # the stage every new ledger line belongs to
FIRST_STAGE = 1  # the stage of a ledger line that names none

# The estimate of a run on a model before a complete stage-2 run on it is measured,
# per FIRST_ESTIMATE_TICKS ticks.
FIRST_ESTIMATE_TICKS = 50
FIRST_ESTIMATES = {"claude-opus-5-5": 6.00, "claude-haiku-5-5": 0.25}
ESTIMATE_MARGIN = 1.25  # on the largest measured cost per tick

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


# --- The ledger: one line per paid run ---------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class LedgerEntry:
    """One paid run, as the ledger records it."""

    run: str  # the run's folder name
    model: str
    ticks: int  # the ticks the run was set to last
    ticks_completed: int  # the ticks Claude reviewed
    complete: bool  # every tick was reviewed, or for a failed turn the planner's schedule stood
    stop_reason: str | None
    tokens: dict[str, int]
    cost: float
    compaction: bool  # the conversation was summarized: the count may be low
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


def stage_of(entry: Mapping[str, Any]) -> int:
    """The stage a ledger line belongs to: stage 1's lines name none."""
    return entry.get("stage", FIRST_STAGE)


def spent(entries: Iterable[Mapping[str, Any]]) -> float:
    """The ledger's total: what all paid runs cost, in every stage."""
    return sum(entry["cost"] for entry in entries)


def spent_by_stage(entries: Iterable[Mapping[str, Any]]) -> dict[int, tuple[float, int]]:
    """Each stage's spend and number of paid runs, by stage; this stage always listed."""
    by_stage: dict[int, tuple[float, int]] = {STAGE: (0.0, 0)}
    for entry in entries:
        total, runs = by_stage.get(stage_of(entry), (0.0, 0))
        by_stage[stage_of(entry)] = (total + entry["cost"], runs + 1)
    return dict(sorted(by_stage.items()))


def measured_cost_per_tick(model: str, entries: Iterable[Mapping[str, Any]]) -> float | None:
    """The largest cost per tick of a complete stage-2 run on `model`; None before one exists."""
    per_tick = [
        entry["cost"] / entry["ticks"]
        for entry in entries
        if stage_of(entry) == STAGE
        and entry["model"] == model
        and entry["complete"]
        and entry["ticks"] > 0
    ]
    return max(per_tick) if per_tick else None


def estimate(model: str, ticks: int, entries: Iterable[Mapping[str, Any]]) -> float:
    """The estimated cost in USD of a `ticks`-tick run on `model`, given the ledger."""
    per_tick = measured_cost_per_tick(model, entries)
    if per_tick is not None:
        return per_tick * ticks * ESTIMATE_MARGIN
    if model not in FIRST_ESTIMATES:
        raise Refused(f"{model} has no first estimate in the budget guard.")
    return FIRST_ESTIMATES[model] * ticks / FIRST_ESTIMATE_TICKS


# --- The guard ----------------------------------------------------------------------


@dataclass
class RunGuard:
    """Watches the cost of a paid run in progress."""

    model: str
    estimate: float
    spent_before: float  # the ledger's total when the run started
    ticks: int
    cost: float = 0.0  # the run's cost at the last check
    costliest_tick: float = 0.0

    def stop_reason(self, usage: Sequence[Usage]) -> str | None:
        """Why the run must stop, given all its usage so far, or None. Call it after every tick."""
        now = cost(self.model, usage)
        self.costliest_tick = max(self.costliest_tick, now - self.cost)
        self.cost = now
        next_tick = max(self.estimate / self.ticks, self.costliest_tick)
        if self.spent_before + now + next_tick > CEILING:
            return f"another tick could take the spend past the ${CEILING:.2f} ceiling"
        return None


def check(model: str, ticks: int, ledger: Path = LEDGER_PATH) -> RunGuard:
    """The guard for a paid run of `ticks` ticks on `model`, if the budget allows the run.

    Raises `Refused` when the model has no price, or when the spend so far
    plus the run's estimate would pass the ceiling.
    """
    _tiers(model)
    entries = read_ledger(ledger)
    so_far, run_estimate = spent(entries), estimate(model, ticks, entries)
    if so_far + run_estimate > CEILING:
        raise Refused(
            f"${so_far:.2f} of the ${CEILING:.2f} budget is spent, and this run's estimate of "
            f"${run_estimate:.2f} would pass it."
        )
    return RunGuard(model, run_estimate, so_far, ticks)
