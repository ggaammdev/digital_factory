"""The tools Claude is given as the operator in the chat, on the control loop.

A planner schedules every tick, and Claude does what a person asks: it looks
things up, sets the autopilot, and changes the schedule. `OperatorTools` is its
only access to the plant. It shares the lookups and the five changes with the
review (`ScheduleTools` in `agent/tools.py`) and differs from it in this:

- a change goes through the `ControlLoop`, so the planner has planned the tick
  again around it by the time it is answered, and a job that was moved is locked
  where it was put. `drop_lock` gives such a job back to the planner;
- an answer to a change never says what it costs or gains in money;
- `get_recent_ticks` and `explain_job` say what happened and why;
- `start_autopilot` and `pause_autopilot` only set how many ticks are left to
  run. No tool moves the plant's clock: whoever drives the loop does that, once
  Claude's turn is over.

The write-back limits of a plant's config cap the five changes. Dropping a lock
and the autopilot aren't limited. The texts are in `agent/operator_answers.py`.
"""

from collections.abc import Callable

from digital_factory.agent.answers import (
    MAX_STOCK_COVER,
    OVERVIEW_ROWS,
    capped,
    fitted,
    repair_effect,
)
from digital_factory.agent.operator_answers import (
    MAX_RECENT,
    covered,
    dropped,
    held,
    loop_overview,
    moved,
    placed_text,
    recent_text,
    released,
)
from digital_factory.agent.tools import ScheduleTools, TurnActivity, read_descriptions
from digital_factory.plant.config import CHANGE_KINDS, PlantConfig, plain_number, plural
from digital_factory.plant.interface import Action, ActionResult
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.loop import MAX_AUTOPILOT_TICKS, ControlLoop
from digital_factory.policies.planners import MIN_STOCK_TARGET

# The tools that change something, or are refused it: a person is shown what came of them.
CHANGING_TOOLS = (*CHANGE_KINDS, "drop_lock", "start_autopilot", "pause_autopilot")


class OperatorTools(ScheduleTools):
    """Claude's tools as the operator (see the module's docstring), on a control loop.

    `functions` gives the methods by tool name and `descriptions` what Claude
    reads of each. `status_text` and `locks_text` aren't tools: a person reads
    them, in the command line.

    `turn` collects, for the decision log, what all of Claude's turns at one tick
    read and did: call `begin_turn` when each of them starts.
    """

    effects = {
        "move_job": moved,
        "hold_job": held,
        "release_job": released,
        "repair_machine": repair_effect,
        "set_stock_cover": covered,
    }

    def __init__(self, loop: ControlLoop) -> None:
        super().__init__(loop.plant, operator_descriptions(loop.plant.config))
        self.loop = loop
        self.turn = TurnActivity.on(loop.plant)
        self._begun_at: int | None = None  # the tick of the last turn that began

    @property
    def settings(self) -> PlannerSettings:
        """The planner's settings in force, the locks included."""
        return self.loop.settings

    def begin_turn(self) -> None:
        """Start a turn of Claude's: the first one at a tick starts a new `turn`, from the plant's
        state now, and another one at the same tick goes on with it."""
        tick = self.plant.snapshot().tick
        if tick != self._begun_at:
            self._begun_at, self.turn = tick, TurnActivity.on(self.plant)

    def functions(self) -> dict[str, Callable[..., str]]:
        """The tool functions Claude is given, by tool name, in order."""
        return {
            "get_overview": self.get_overview,
            "find_orders": self.find_orders,
            "get_machine": self.get_machine,
            "get_family": self.get_family,
            "get_recent_ticks": self.get_recent_ticks,
            "explain_job": self.explain_job,
            "start_autopilot": self.start_autopilot,
            "pause_autopilot": self.pause_autopilot,
            "move_job": self.move_job,
            "drop_lock": self.drop_lock,
            "hold_job": self.hold_job,
            "release_job": self.release_job,
            "repair_machine": self.repair_machine,
            "set_stock_cover": self.set_stock_cover,
            "log_issue": self.log_issue,
        }

    # --- The state feed ---

    def get_overview(self) -> str:
        """The plant's state in short, and what needs attention."""
        return self._read(
            "get_overview",
            lambda state, rows: loop_overview(self.loop, state, rows),
            OVERVIEW_ROWS,
        )

    def status_text(self) -> str:
        """The overview for a person, which isn't one of Claude's reads."""
        state = self._state()
        return fitted(lambda rows: loop_overview(self.loop, state, rows), OVERVIEW_ROWS)

    def locks_text(self) -> str:
        """The jobs a person locked or holds, for a person, which isn't one of Claude's reads."""
        return placed_text(self._state())

    def find_orders(
        self,
        status: str | None = None,
        family: str | None = None,
        sku: str | None = None,
        machine: str | None = None,
        order: str | None = None,
    ) -> str:
        """
        Finds open orders.

        Args:
            status: One of open, late, at_risk, rush, held and unassigned. Left out: open.
            family: Only orders of this product family, such as F001.
            sku: Only orders of this SKU, such as F001-002.
            machine: Only orders whose job is in this machine's queue, such as M01.
            order: Only the order with this id, such as O12-1.
        """
        return self._find(status, family, sku, machine, order)

    def get_recent_ticks(self, ticks: int) -> str:
        """
        Shows what the last ticks brought.

        Args:
            ticks: How many ticks to look back, a whole number from 1 to 25.
        """
        return self._read(
            "get_recent_ticks", lambda _, rows: recent_text(self.loop, ticks, rows), MAX_RECENT
        )

    def explain_job(self, job: str) -> str:
        """
        Explains why a job is where it is.

        Args:
            job: The job's id, such as J12.
        """
        name, explain = self._name(job), self.loop.planner.explain
        return self._read(
            "explain_job",
            lambda s, _: explain(s.snapshot, s.forecast, s.settings, s.config, name),
            1,
        )

    # --- The autopilot ---

    def start_autopilot(self, ticks: int) -> str:
        """
        Sets the autopilot to run some ticks.

        Args:
            ticks: How many ticks to run, a whole number from 1 to 500.
        """
        return self._answer(Action("start_autopilot", {"ticks": ticks}), self._start(ticks))

    def _start(self, ticks: int) -> ActionResult:
        left = self.loop.remaining
        try:
            self.loop.start(ticks)
        except ValueError as error:  # not a number of ticks it can run
            return ActionResult(False, str(error))
        if self.loop.stopped:
            return ActionResult(False, f"The autopilot can't run a tick. {self.loop.stopped}")
        instead = f", in place of the {left} it had left" if left else ""
        return ActionResult(
            True,
            f"Autopilot set to run {plural(ticks, 'tick')}{instead}. They start when your reply is "
            f"over; until then the plant stays at tick {self.plant.snapshot().tick}.",
        )

    def pause_autopilot(self) -> str:
        """Pauses the autopilot."""
        left = self.loop.remaining
        self.loop.pause()
        if left:
            message = (
                f"Autopilot paused with {plural(left, 'tick')} left, which it won't run. The plant "
                f"stays at tick {self.plant.snapshot().tick}."
            )
        else:
            message = "The autopilot isn't running."
        return self._answer(Action("pause_autopilot"), ActionResult(bool(left), message))

    def _answer(self, change: Action, result: ActionResult) -> str:
        """Record a change that no write-back limit covers, and answer with its message."""
        self._record(change, result)
        return capped(result.message)

    # --- The write-back path ---

    def drop_lock(self, job: str) -> str:
        """
        Gives a locked job back to the planner.

        Args:
            job: The job's id, such as J12.
        """
        name, before = self._name(job), self._state()
        change = Action("drop_lock", {"job": name})
        try:
            self.loop.drop_lock(name)
        except ValueError as error:  # it has no lock
            return self._answer(change, ActionResult(False, str(error)))
        message = f"Lock of {name} dropped: the planner treats it like any other job again."
        answer = self._answer(change, ActionResult(True, message))
        return capped(f"{answer}\n{dropped(before, self._state(), name)}")

    def _send(self, action: Action) -> ActionResult:
        return self.loop.change(action)

    def _use_cover(self, family: str, ticks: int) -> None:
        self.loop.set_cover(family, ticks)


def operator_descriptions(config: PlantConfig) -> dict[str, str]:
    """The description Claude reads for each of the operator's tools, by name. Like the review's
    (`agent/tools.py`), they are as long for a large catalog as for a small one."""
    reads = read_descriptions(config)
    reads["get_overview"] += (
        " It also gives the ticks the autopilot has left and the locked jobs. In every answer "
        "'locked' marks a job a person placed, and 'held' one a person holds."
    )
    reads["find_orders"] += " To look up one order, give its id as order."
    return reads | _history_descriptions() | _autopilot_descriptions() | _change_descriptions()


def _history_descriptions() -> dict[str, str]:
    return {
        "get_recent_ticks": (
            f"Returns what the last ticks brought, up to {MAX_RECENT} of them: the orders shipped, "
            "late and cancelled, the units lost and the money that changed hands, in all, and then "
            "a line a tick with what the planner did."
        ),
        "explain_job": (
            "Returns why a job is where it is: the planner's rule or the choice that put another "
            "job ahead of it, and the facts that differ, or that a person locked or holds it. Ask "
            "it for any question about the order of the jobs, and add no reasons of your own."
        ),
    }


def _autopilot_descriptions() -> dict[str, str]:
    return {
        "start_autopilot": (
            f"Sets the autopilot to run 1 to {MAX_AUTOPILOT_TICKS} ticks, in place of any it had "
            "left. The planner and the plant run them alone, after your reply is over, so you "
            "can't see in this turn what they bring."
        ),
        "pause_autopilot": (
            "Pauses the autopilot: it doesn't run the ticks it has left, and the plant stays at "
            "its tick."
        ),
    }


def _change_descriptions() -> dict[str, str]:
    return {
        "move_job": (
            "Moves a queued job, or a held one, which stays held, to a position in the queue of "
            "any machine of its group, and locks it there: until it is made or its lock is "
            "dropped, the planner leaves it there and plans the other jobs around it. The newest "
            "lock gets the place it asks for, and older ones may move back. The answer gives the "
            "job's place and expected finish, now and before."
        ),
        "drop_lock": (
            "Drops the lock of a job: the planner treats it like any other job again. A held job "
            "stays held."
        ),
        "hold_job": (
            "Holds a queued job: its machine skips it, in later ticks too, until it is released. "
            "The planner never releases it, and queues no other job for its orders."
        ),
        "release_job": (
            "Releases a held job: its machine makes it when its turn in the queue comes. A lock it "
            "had still holds."
        ),
        "repair_machine": (
            "Repairs a machine at once, for its repair cost: its health is 100% again, and if it "
            "was broken its jobs go on. The planner repairs broken and worn machines by itself, as "
            "far as the cash goes."
        ),
        "set_stock_cover": (
            "Sets how many ticks of expected demand the planner keeps in stock for each SKU of a "
            f"family made to stock, from 0 (none) to {MAX_STOCK_COVER}, until it is set again. The "
            "planner plans with it at once. It works in steps: a SKU whose target is under "
            f"{plain_number(MIN_STOCK_TARGET)} units isn't stocked at all, and one below its "
            "target gets a job of at least the family's largest order. So a small change may do "
            "nothing, and a larger one may queue many jobs: the answer says how many."
        ),
        "log_issue": (
            "Records, for a person to read, a request these tools can't carry out or a problem "
            "with the plant. It changes nothing."
        ),
    }
