"""The budget guard: prices, the spend ledger and the ceiling for paid runs.

Every agent run on Claude is billed. The guard keeps all paid evaluation under
a ceiling of $50.00:

- Before a paid run, `check` refuses it when the spend so far (the ledger's
  total) plus the run's estimate would pass the ceiling, or when its model has
  no price here. A run's estimate scales with its ticks. Until a complete
  72-tick run on the model is in the ledger, it is the first estimate below;
  after that, the costliest complete 72-tick run on the model times 1.25.
- During the run, `RunGuard.stop_reason` stops it after a tick once it has
  cost more than twice its estimate, or once another tick could take the
  spend past the ceiling.
- Every paid run adds one line to the ledger, `runs/ledger.jsonl`, however
  it ends, with its tokens by type and its cost.

Each request is priced on its own (`agent/usage.py` says what is counted),
at the prices below, in USD per million tokens.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from digital_factory.agent.usage import RequestUsage

CEILING = 50.00
LEDGER_PATH = Path("runs") / "ledger.jsonl"

FULL_RUN_TICKS = 72
# The estimate of a 72-tick run on a model before one is measured.
FIRST_ESTIMATES = {"claude-opus-5-5": 6.00, "claude-haiku-5-5": 0.25}
ESTIMATE_MARGIN = 1.25  # on the costliest measured run
STOP_FACTOR = 2  # a run in progress stops once it costs more than this times its estimate

MILLION = 1_000_000
# The table has no price for cache writes kept for 1 hour (the agent keeps them
# for 5 minutes). Should one appear, it is priced at twice the input price,
# what the API charges for them.
ONE_HOUR_WRITE_FACTOR = 2


class Refused(Exception):
    """A run that may not start, with the reason."""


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


def request_cost(model: str, usage: RequestUsage) -> float:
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


def cost(model: str, usage: Iterable[RequestUsage]) -> float:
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
    ticks_completed: int  # the ticks the agent ran
    complete: bool  # the agent ran every tick, and nothing stopped it
    stop_reason: str | None
    tokens: dict[str, int]
    cost: float
    compaction: bool  # the conversation was summarized: the count may be low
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


def spent(entries: Iterable[dict[str, Any]]) -> float:
    """The ledger's total: what all paid runs cost."""
    return sum(entry["cost"] for entry in entries)


def estimate(model: str, ticks: int, entries: Iterable[dict[str, Any]]) -> float:
    """The estimated cost in USD of a `ticks`-tick run on `model`, given the ledger."""
    measured = [
        entry["cost"]
        for entry in entries
        if entry["model"] == model and entry["complete"] and entry["ticks"] == FULL_RUN_TICKS
    ]
    full_run = max(measured) * ESTIMATE_MARGIN if measured else FIRST_ESTIMATES.get(model)
    if full_run is None:
        raise Refused(f"{model} has no first estimate in the budget guard.")
    return full_run * ticks / FULL_RUN_TICKS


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

    def stop_reason(self, usage: Sequence[RequestUsage]) -> str | None:
        """Why the run must stop, given all its usage so far, or None. Call it after every tick."""
        now = cost(self.model, usage)
        self.costliest_tick = max(self.costliest_tick, now - self.cost)
        self.cost = now
        if now > STOP_FACTOR * self.estimate:
            return f"it cost ${now:.2f}, more than twice its estimate of ${self.estimate:.2f}"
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
