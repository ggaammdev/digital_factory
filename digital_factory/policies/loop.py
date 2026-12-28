"""The control loop without Claude: a planner runs the plant, and works around a person's changes.

`ControlLoop` moves a plant on, one tick after another. While it is at rest the
plant's tick is planned and not yet worked, so the schedule a person looks at is
the one about to be made:

- `step` works the planned tick and plans the next one.
- `change` is a person's change to the schedule, and `set_cover` and `drop_lock`
  are a person's changes to the planner's settings. The planner then plans the
  same tick again around the change. None of them moves the clock.
- `start` and `pause` are the autopilot: `remaining` ticks still to run. The loop
  neither waits nor starts a thread: whoever drives it calls `step` while
  `remaining` is above 0, and may take a change between two ticks.

A job a person moves is locked where it was put (`policies/locks.py`) until it is
made or its lock is dropped. The loop keeps the locks, in `settings`.

The tick at rest has one planner row in the decision log, however often it is
planned: the state the planner saw the first time, everything it did since, and
the settings it planned with last. A person's own changes aren't in it.

An exception of the planner or the plant can leave a tick worked and the next one
not planned, or a change made and not planned around. So the loop is `broken` from
then on, and refuses to go on.

One thread owns the loop and its plant. Nothing here is locked against another
thread, so a user interface with several calls the loop from one of them only.
"""

from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from digital_factory.decision_log import DecisionLog
from digital_factory.plant.interface import Action, ActionResult, Plant
from digital_factory.policies.base import (
    Plan,
    PlannedTick,
    Planner,
    PlannerSettings,
    plan_and_apply,
    planner_row,
)
from digital_factory.policies.locks import Lock, add_lock, drop, refresh

MAX_AUTOPILOT_TICKS = 500  # the most ticks one `start` runs
RECENT_TICKS = 50  # how many worked ticks `recent` keeps


@dataclass(frozen=True)
class RecentTick:
    """A tick the loop worked: what it brought, and what the planner did at it.

    The planner's part is its note, not its actions: those are in the decision
    log, and filling the stock of a large catalog takes one for every SKU.
    """

    tick: int
    totals: Mapping[str, Any]  # the plant's `last_tick`
    note: str


class ControlLoop:
    """A planner running a plant, with a person's changes (see the module's docstring).

    `settings` are the planner's settings in force, the locks included. `remaining` is how many
    ticks the autopilot still has to run. `stopped` says, in words, why the plant could run no
    more of them, until the next `start`; it is None when the autopilot ran them all or was
    paused. `recent` holds the last `RECENT_TICKS` ticks worked, oldest first.

    An exception of the planner or the plant reaches the caller, and stays in `broken`: whoever
    didn't see it, because it came while Claude called a tool, finds it there. After it `step`,
    `start` and every change raise RuntimeError. What the loop only refuses, with a ValueError,
    changes nothing and doesn't break it.
    """

    def __init__(
        self,
        plant: Plant,
        planner: Planner,
        settings: PlannerSettings,
        decisions: DecisionLog | None = None,
    ) -> None:
        """Plans the plant's tick at once, and records it in `decisions` if given."""
        self.plant = plant
        self.planner = planner
        self.settings = settings
        self.decisions = decisions
        self.remaining = 0
        self.stopped: str | None = None
        self.recent: deque[RecentTick] = deque(maxlen=RECENT_TICKS)
        self.broken: BaseException | None = None
        self._planned = self._plan()

    @property
    def plan(self) -> Plan:
        """What the planner did at the tick at rest: all its actions so far, and its note."""
        return self._planned.plan

    def _refuse_if_broken(self) -> None:
        if self.broken is not None:
            raise RuntimeError(
                "The planner or the plant failed halfway through a tick or a change, so the plant "
                f"can't go on ({type(self.broken).__name__}: {self.broken})."
            ) from self.broken

    @contextmanager
    def _all_or_broken(self) -> Iterator[None]:
        """Around what must be done to its end: whatever breaks it off leaves the loop broken."""
        try:
            yield
        except BaseException as error:  # Ctrl+C leaves it half done too
            self.broken = error
            raise

    # --- The clock ---

    def step(self) -> None:
        """Work the planned tick, then plan the next one.

        A tick worked during an autopilot run counts as one of its ticks. When the plant's
        orders end at this tick, it can't be worked: raises ValueError, saying so, and changes
        nothing. The autopilot stops before that. A plant without the cash to go on can still
        be stepped: its time passes.
        """
        self._refuse_if_broken()
        self.plant.check_run(1)
        with self._all_or_broken():
            before = self.plant.snapshot()
            self.plant.tick()
            after = self.plant.snapshot()
            self._set_locks(refresh(self.settings.locks, before, after))
            self.recent.append(RecentTick(before.tick, after.last_tick, self.plan.note))
            self.remaining = max(0, self.remaining - 1)
            self._planned = self._plan()
            self._stop_if_over()

    def start(self, ticks: int) -> None:
        """Set the autopilot to run `ticks` ticks from here, in place of any it had left.

        Raises ValueError unless `ticks` is 1 to `MAX_AUTOPILOT_TICKS`. A run may be longer than
        the plant's orders: it stops where they end. If no tick can be run at all, it is over at
        once, and `stopped` says why.
        """
        self._refuse_if_broken()
        if not isinstance(ticks, int) or not 1 <= ticks <= MAX_AUTOPILOT_TICKS:
            raise ValueError(
                f"The autopilot runs 1 to {MAX_AUTOPILOT_TICKS} ticks at a time, not {ticks!r}."
            )
        with self._all_or_broken():
            self.remaining, self.stopped = ticks, None
            self._stop_if_over()

    def pause(self) -> None:
        """End the autopilot's run. The plant stays where it is, with its tick planned."""
        self.remaining = 0

    def _stop_if_over(self) -> None:
        """End the autopilot's run, and say why in `stopped`, if the plant can't go on."""
        if self.remaining and (reason := self._over()):
            self.remaining, self.stopped = 0, reason

    def _over(self) -> str | None:
        """Why no tick is left to run on autopilot, in a sentence, or None."""
        try:
            self.plant.check_run(1)
        except ValueError as error:  # its orders end here
            return str(error)
        stalled = self.plant.stalled_reason()
        return f"The plant can't go on: {stalled}." if stalled else None

    # --- A person's changes ---

    def change(self, action: Action) -> ActionResult:
        """A person's change: the plant performs it, and the planner plans the tick again around
        it. Returns the plant's answer. A change the plant refuses changes nothing.

        A job that was moved is locked at the place it got. After any other change the locks
        follow the queues.
        """
        self._refuse_if_broken()
        with self._all_or_broken():
            before = self.plant.snapshot()
            result = self.plant.apply(action)
            if result.ok:
                locks, after = self.settings.locks, self.plant.snapshot()
                if action.kind == "move_job":
                    self._set_locks(add_lock(locks, after, action.args["job"]))
                else:
                    self._set_locks(refresh(locks, before, after))
                self._plan_again()
        return result

    def set_cover(self, family: str, ticks: int) -> None:
        """Keep `ticks` ticks of expected demand in stock for each SKU of a family made to stock,
        and plan the tick again. Raises ValueError, in words, when `family` isn't such a family
        or `ticks` isn't a whole number from 0 up."""
        self._refuse_if_broken()
        if not any(f.name == family and f.kind == "stock" for f in self.plant.config.families):
            raise ValueError(
                f"No family made to stock is named {family!r}: only such a family has a cover."
            )
        if not isinstance(ticks, int) or ticks < 0:
            raise ValueError(f"A cover is a whole number of ticks, 0 or more, not {ticks!r}.")
        with self._all_or_broken():
            cover = {**self.settings.stock_cover, family: ticks}
            self.settings = replace(self.settings, stock_cover=cover)
            self._plan_again()

    def drop_lock(self, job: str) -> None:
        """Give a job a person placed back to the planner, and plan the tick again. A held job
        stays held. Raises ValueError, in words, when the job has no lock."""
        self._refuse_if_broken()
        if all(lock.job != job for lock in self.settings.locks):
            raise ValueError(f"Job {job} isn't locked.")
        with self._all_or_broken():
            self._set_locks(drop(self.settings.locks, job))
            self._plan_again()

    def _set_locks(self, locks: tuple[Lock, ...]) -> None:
        self.settings = replace(self.settings, locks=locks)

    # --- Planning ---

    def _plan_again(self) -> None:
        """Plan the tick at rest once more, after a change."""
        self._planned = self._plan(self._planned)

    def _plan(self, earlier: PlannedTick | None = None) -> PlannedTick:
        """Plan the plant's tick, after what the planner did `earlier` at the same tick if it
        planned it before, and write the tick's row in the decision log."""
        planned = plan_and_apply(self.plant, self.planner, self.settings, earlier)
        if self.decisions is not None:
            self.decisions.record(
                planner_row(planned, self.planner, self.settings, self.plant.config)
            )
        return planned
