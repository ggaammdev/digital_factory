"""The tools Claude is given in a review: reads of the plant, and the changes it may make to the
schedule.

`PlantTools` is Claude's only access to the plant, through the `Plant`
interface:

- the read tools are the state feed: an overview, and lookups of orders, a
  machine and a family;
- the change tools are the write-back path. Claude may move, hold and release
  a job, repair a machine, and change a stock family's cover, a setting of the
  planner's. It never queues or cancels a job: that is the planner's part;
- `log_issue` records a request Claude can't carry out.

A plant whose config has write-back limits has its changes checked against
them first (`WriteBackLimits`). The answers are short plain text written for
the model, by `agent/answers.py`, and none grows with the number of SKUs.

`ScheduleTools` is the part that the operator's tools in the chat
(`agent/operator_tools.py`) share: the lookups, the five changes and the record
of both.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from digital_factory.agent.answers import (
    LOOKUP_ROWS,
    MAX_STOCK_COVER,
    OVERVIEW_ROWS,
    Search,
    State,
    capped,
    cover_effect,
    family_text,
    fitted,
    job_effect,
    machine_text,
    named,
    no_family,
    orders_text,
    overview_text,
    repair_effect,
)
from digital_factory.decision_log import action_entry
from digital_factory.plant.config import PlantConfig, dollars, names, plain_number, plural
from digital_factory.plant.interface import Action, ActionResult, Plant, Snapshot
from digital_factory.plant.summary import summarize
from digital_factory.policies.base import Plan, PlannerSettings
from digital_factory.policies.planners import MIN_STOCK_TARGET

# How the message of a change the write-back limits refuse starts.
REFUSED_BY_LIMITS = "Refused by the write-back limits: "
# How the answer to a change starts on a plant that doesn't apply it (shadow mode).
SHADOW_PREFIX = "[Shadow mode: recorded, not applied] "
# What a person reads of the planner's part of a tick that no turn has started yet.
NOT_PLANNED = Plan((), "nothing yet. It schedules the tick when the tick's turn starts.")


@dataclass
class TurnActivity:
    """What Claude saw and did in one turn, or as the operator in all its turns at one tick, for
    the decision log.

    `snapshot` is the plant's state when the turn began, after the planner's
    actions, and `state` its summary (`plant/summary.py`). `plan` is what the
    planner did this tick (None when not known), `reads` the read tools called,
    in order, and `actions` each change with what became of it, as
    `decision_log.action_entry` gives it.
    """

    snapshot: Snapshot
    state: dict[str, Any]
    plan: Plan | None = None
    reads: list[str] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def on(cls, plant: Plant, plan: Plan | None = None) -> "TurnActivity":
        """The activity of a turn that begins on the plant's state now."""
        snapshot = plant.snapshot()
        return cls(snapshot, summarize(snapshot, plant.forecast(), plant.config), plan)


class WriteBackLimits:
    """A plant config's write-back limits, and what Claude's changes used of them in a tick.

    Only accepted changes count, of any of the five kinds, and they count in
    the tick the plant was at: a turn that fails leaves the clock where it was,
    so the next turn's changes count in the same tick. A change that would pass
    a limit is refused whole. Only repairs cost anything. A config without
    limits refuses nothing, and the planner is never limited.
    """

    def __init__(self, config: PlantConfig) -> None:
        self.config = config
        self.tick: int | None = None  # the tick counted
        self.changes = 0  # accepted changes in it
        self.spend = 0.0  # $ its repairs cost

    def refusal(self, change: Action, tick: int) -> str | None:
        """Why the limits refuse `change` at `tick`, or None if they allow it."""
        if tick != self.tick:
            self.tick, self.changes, self.spend = tick, 0, 0.0
        limits = self.config.limits
        allowed, changes = limits.allowed_actions, limits.max_changes_per_tick
        spend, cost = limits.max_spend_per_tick, self._cost(change)
        if allowed is not None and change.kind not in allowed:
            return f"{REFUSED_BY_LIMITS}the allowed changes are {names(allowed)}."
        if changes is not None and self.changes >= changes:
            return (
                f"{REFUSED_BY_LIMITS}at most {plural(changes, 'change')} a tick, and "
                f"{self.changes} already made this tick."
            )
        if spend is not None and self.spend + cost > spend:
            return (
                f"{REFUSED_BY_LIMITS}at most {dollars(spend)} spent on repairs a tick, and "
                f"{dollars(self.spend)} already spent this tick; this would cost {dollars(cost)}."
            )
        return None

    def count(self, change: Action) -> None:
        """Count an accepted change, in the tick of the last `refusal` check."""
        self.changes += 1
        self.spend += self._cost(change)

    def _cost(self, change: Action) -> float:
        """What the plant charges for a change: a repair's cost. Nothing for a machine it
        doesn't have: it refuses that repair."""
        if change.kind != "repair_machine":
            return 0.0
        machine = named(self.config.machines, change.args["machine"])
        return machine.repair_cost if machine else 0.0


class ScheduleTools(ABC):
    """The tools that a review and the operator share: the lookups, the five changes to the
    schedule, and the record of both.

    `find_orders`, `get_machine` and `get_family` read the plant as it is when
    called, so they show the changes made earlier in the turn. A change is
    checked against the config's write-back limits (`limits`), then made, and
    recorded in `turn` whether it was accepted or refused. It answers with what
    the plant says and, when it was accepted, with what it did.

    `descriptions` holds the description Claude reads for each tool, and each
    method's docstring describes its arguments to Claude.

    A subclass gives the tools it has (`functions`), the planner's `settings` in
    force, the `turn`, the text on what each change did (`effects`), and how one
    is made (`_send`, `_use_cover`).
    """

    settings: PlannerSettings
    turn: TurnActivity
    # Kind of change -> what it did, in words, from the states before and after it and the name
    # of the job, machine or family it was made to.
    effects: Mapping[str, Callable[[State, State, str], str]]

    def __init__(self, plant: Plant, descriptions: Mapping[str, str]) -> None:
        self.plant = plant
        self.descriptions = descriptions
        self.limits = WriteBackLimits(plant.config)

    @abstractmethod
    def functions(self) -> dict[str, Callable[..., str]]:
        """The tool functions Claude is given, by tool name, in order."""

    @abstractmethod
    def _send(self, action: Action) -> ActionResult:
        """Have the plant perform an action."""

    @abstractmethod
    def _use_cover(self, family: str, ticks: int) -> None:
        """Put a new stock cover of a family into the planner's settings."""

    def _state(self) -> State:
        """The plant's state now, to write an answer from."""
        plant = self.plant
        return State(plant.snapshot(), plant.forecast(), self.settings, plant.config)

    def _name(self, given: str) -> str:
        """A name as the plant writes it, from one Claude gives: without spaces around it, and
        in capitals ('m02', 'j72') unless the config has it as it is."""
        name, config = given.strip(), self.plant.config
        if named(config.machines, name) or named(config.families, name) or config.has_sku(name):
            return name
        return name.upper()

    # --- The state feed ---

    def _read(self, tool: str, write: Callable[[State, int], str], rows: int) -> str:
        """A read tool's answer, within the size limit: `write` gives its text from the plant's
        state now, with its lists cut at a number of rows, at most `rows`."""
        self.turn.reads.append(tool)
        state = self._state()
        return fitted(lambda most: write(state, most), rows)

    def find_orders(
        self,
        status: str | None = None,
        family: str | None = None,
        sku: str | None = None,
        machine: str | None = None,
    ) -> str:
        """
        Finds open orders.

        Args:
            status: One of open, late, at_risk, rush, held and unassigned. Left out: open.
            family: Only orders of this product family, such as F001.
            sku: Only orders of this SKU, such as F001-002.
            machine: Only orders whose job is in this machine's queue, such as M01.
        """
        return self._find(status, family, sku, machine)

    def _find(self, status: str | None, *given: str | None) -> str:
        """What `find_orders` answers to a status and the names in a `Search`, in its order."""
        words = (status or "open").strip().lower().replace(" ", "_")  # "At risk" as at_risk
        search = Search(words, *(name and self._name(name) for name in given))
        return self._read(
            "find_orders", lambda state, rows: orders_text(state, search, rows), LOOKUP_ROWS
        )

    def get_machine(self, machine: str) -> str:
        """
        Shows one machine and its queue.

        Args:
            machine: The machine's name, such as M01.
        """
        name = self._name(machine)
        return self._read(
            "get_machine", lambda state, rows: machine_text(state, name, rows), LOOKUP_ROWS
        )

    def get_family(self, family: str) -> str:
        """
        Shows one product family and its jobs.

        Args:
            family: The family's name, such as F001.
        """
        name = self._name(family)
        return self._read(
            "get_family", lambda state, rows: family_text(state, name, rows), LOOKUP_ROWS
        )

    # --- The write-back path ---

    @property
    def _prefix(self) -> str:
        """How an answer that doesn't come from the plant starts: as the plant's own do."""
        return "" if self.plant.applies_actions else SHADOW_PREFIX

    def _record(self, change: Action, result: ActionResult) -> None:
        """Note in the turn a change and what became of it, accepted or refused."""
        self.turn.actions.append(action_entry(change, result, self.plant.applies_actions))

    def _change(self, change: Action, name: str) -> str:
        """Make a change, unless it would pass a write-back limit, and record it. `name` is that
        of the job, machine or family it is made to.

        The answer is the message of who took or refused it and, for an accepted
        change, what `effects` say of the states before and after it.
        """
        before = self._state()
        refusal = self.limits.refusal(change, before.snapshot.tick)
        if refusal is not None:
            result = ActionResult(False, self._prefix + refusal)
        elif change.kind == "set_stock_cover":  # a setting of the planner's: no plant sees it
            result = self._set_cover(change)
        else:
            result = self._send(change)
        self._record(change, result)
        if not result.ok:
            return capped(result.message)
        self.limits.count(change)
        return capped(f"{result.message}\n{self.effects[change.kind](before, self._state(), name)}")

    def move_job(self, job: str, machine: str, position: int) -> str:
        """
        Moves a job to a position in a machine's queue.

        Args:
            job: The job's id, such as J12.
            machine: The machine to make it on, of the job's machine group, such as M01.
            position: Its place among the jobs waiting there. 0 is next after the running job.
        """
        name = self._name(job)
        args = {"job": name, "machine": self._name(machine), "position": position}
        return self._change(Action("move_job", args), name)

    def hold_job(self, job: str) -> str:
        """
        Holds a queued job, so that its machine skips it.

        Args:
            job: The job's id, such as J12.
        """
        name = self._name(job)
        return self._change(Action("hold_job", {"job": name}), name)

    def release_job(self, job: str) -> str:
        """
        Releases a held job.

        Args:
            job: The job's id, such as J12.
        """
        name = self._name(job)
        return self._change(Action("release_job", {"job": name}), name)

    def repair_machine(self, machine: str) -> str:
        """
        Repairs a machine.

        Args:
            machine: The machine's name, such as M01.
        """
        name = self._name(machine)
        return self._change(Action("repair_machine", {"machine": name}), name)

    def set_stock_cover(self, family: str, ticks: int) -> str:
        """
        Sets the stock cover of a family made to stock.

        Args:
            family: The family's name, such as F002.
            ticks: Ticks of expected demand to keep in stock, a whole number from 0 to 48.
        """
        name = self._name(family)
        return self._change(Action("set_stock_cover", {"family": name, "ticks": ticks}), name)

    def _set_cover(self, change: Action) -> ActionResult:
        """Change the planner's settings, or refuse to and say why: what the plant's `apply` is
        to the other changes."""
        family, ticks = change.args["family"], change.args["ticks"]
        problem = self._cover_problem(family, ticks)
        if problem is not None:
            return ActionResult(False, self._prefix + problem)
        was = self.settings.stock_cover.get(family, 0)
        self._use_cover(family, ticks)
        return ActionResult(
            True,
            f"{self._prefix}Stock cover of {family} set to {plural(ticks, 'tick')}; it was {was}.",
        )

    def _cover_problem(self, name: str, ticks: Any) -> str | None:
        """Why a stock family's cover can't be set to `ticks`, or None."""
        config = self.plant.config
        family = named(config.families, name)
        if family is None:
            return no_family(config, name)
        if family.kind != "stock":
            return f"{name} is made to order: only a family made to stock has a cover."
        if type(ticks) is not int or not 0 <= ticks <= MAX_STOCK_COVER:
            return f"A cover is a whole number of ticks from 0 to {MAX_STOCK_COVER}, not {ticks!r}."
        if ticks == self.settings.stock_cover.get(name, 0):
            return f"The stock cover of {name} is {plural(ticks, 'tick')} already."
        return None

    def log_issue(self, category: str, description: str) -> str:
        """
        Records a request you can't carry out.

        Args:
            category: The category of the issue, such as NOT_POSSIBLE.
            description: What was asked for, or what is wrong.
        """
        return self.plant.log_issue(category, description)


class PlantTools(ScheduleTools):
    """The tools Claude is given in a review: its only access to the plant, through the `Plant`
    interface.

    To the lookups and changes it shares (`ScheduleTools`) it adds
    `get_overview`. `move_job`, `hold_job`, `release_job` and `repair_machine`
    send the plant an `Action`; `set_stock_cover` replaces `settings`.
    `log_issue` changes nothing. `functions` gives the methods by tool name.
    `status_text` isn't a tool: it is the overview for a person.

    `settings` are the planner's settings in force: plan the next tick with
    them. On a plant that doesn't apply actions (shadow mode) a changed cover
    lasts for the turn only, as the other changes do: `begin_turn` goes back to
    the settings given here.

    `turn` collects what the current turn read and did, for the decision log;
    `begin_turn` starts a new one.
    """

    effects = {
        "move_job": job_effect,
        "hold_job": job_effect,
        "release_job": job_effect,
        "repair_machine": repair_effect,
        "set_stock_cover": cover_effect,
    }

    def __init__(self, plant: Plant, settings: PlannerSettings) -> None:
        super().__init__(plant, tool_descriptions(plant.config))
        self.settings = self._given = settings
        self.begin_turn()

    def begin_turn(self, plan: Plan | None = None) -> None:
        """Start collecting a new turn from the plant's state now, after the planner carried
        out its `plan` for the tick."""
        if not self.plant.applies_actions:
            self.settings = self._given
        self.turn = TurnActivity.on(self.plant, plan)

    def functions(self) -> dict[str, Callable[..., str]]:
        """The tool functions Claude is given, by tool name, in order."""
        return {
            "get_overview": self.get_overview,
            "find_orders": self.find_orders,
            "get_machine": self.get_machine,
            "get_family": self.get_family,
            "move_job": self.move_job,
            "hold_job": self.hold_job,
            "release_job": self.release_job,
            "repair_machine": self.repair_machine,
            "set_stock_cover": self.set_stock_cover,
            "log_issue": self.log_issue,
        }

    def get_overview(self) -> str:
        """The plant's state in short, and what needs attention."""
        plan = self.turn.plan
        return self._read(
            "get_overview", lambda state, rows: overview_text(state, plan, rows), OVERVIEW_ROWS
        )

    def status_text(self) -> str:
        """The overview for a person, at any time. It isn't one of Claude's reads, and it changes
        nothing, so the turn in progress or to come is as if nobody had asked."""
        state = self._state()
        planned = self.turn.plan if self.turn.snapshot.tick == state.snapshot.tick else None
        plan = planned or NOT_PLANNED
        return fitted(lambda rows: overview_text(state, plan, rows), OVERVIEW_ROWS)

    def _send(self, action: Action) -> ActionResult:
        return self.plant.apply(action)

    def _use_cover(self, family: str, ticks: int) -> None:
        cover = {**self.settings.stock_cover, family: ticks}
        self.settings = replace(self.settings, stock_cover=cover)


def tool_descriptions(config: PlantConfig) -> dict[str, str]:
    """The description Claude reads for each tool, by name.

    They give the plant's totals and its machine groups, and never list its
    families or SKUs, so they are as long for a large catalog as for a small one.
    """
    return read_descriptions(config) | _change_descriptions()


def read_descriptions(config: PlantConfig) -> dict[str, str]:
    """The descriptions of the read tools that a review and the operator share."""
    plant = (
        f"{plural(len(config.machines), 'machine')} in "
        f"{plural(len(config.groups), 'machine group')} "
        f"({names(group.name for group in config.groups)})"
    )
    return {
        "get_overview": (
            "Returns the plant's state in short and what needs attention; read it first: the "
            "tick, cash, orders and jobs in all, what the last tick brought, a line for each "
            "machine group with the ticks of queued work and the health of its machines (the "
            f"plant has {plant}), what the planner did this tick, and the stock covers changed "
            f"from the plant's own. Then the exceptions, at most {OVERVIEW_ROWS} of each, the "
            "most costly first: late orders, orders at risk, broken machines with queued work, "
            "held jobs, other rush orders, and stock families with jobs for SKUs below cover. An "
            "order's line gives its units (x) and worth, its due tick and expected finish, its "
            "job, and the job's machine and position in the queue (pos 0 is next after the "
            "running job). 'loses' is the money that waiting until the expected finish still "
            "costs if nothing changes: an order's penalty, or the stock sales lost, at price "
            "less materials."
        ),
        "find_orders": (
            f"Returns the open orders that match every filter given, at most {LOOKUP_ROWS}, the "
            "most costly first, each with its job, machine and position. The filters: status is "
            "open (all of them), late (due tick passed), at_risk (expected to finish after the "
            "due tick), rush, held (its job is held) or unassigned (in no job); family, sku and "
            "machine are names. Only made-to-order families have open orders."
        ),
        "get_machine": (
            f"Returns one of the plant's {plural(len(config.machines), 'machine')}: whether it "
            "works, its health, rate, changeover time and repair cost, the queued work of the "
            "other machines of its group, and its queue in order. Each job's line has its "
            "position (0 is next after the running job; move_job uses the same numbers), SKU, "
            "units, orders, due tick, expected finish, and whether it needs a changeover. At "
            f"most {LOOKUP_ROWS} jobs."
        ),
        "get_family": (
            f"Returns one of the plant's {len(config.families)} product families: made to stock "
            "or to order, its machine group, price, stock, forecast for the next "
            f"{plural(config.forecast_horizon, 'tick')}, its late and other open orders, and "
            f"its jobs with their machines and positions, at most {LOOKUP_ROWS}. For a family "
            "made to stock, also its cover (the ticks of expected demand the planner keeps in "
            "stock), how many SKUs that stocks, what the others would sell, which is lost, and "
            "how long a job's units last."
        ),
    }


def _change_descriptions() -> dict[str, str]:
    return {
        "move_job": (
            "Moves a queued job, or a held one, which stays held, to a position in the queue of "
            "any machine of its group. The answer gives the job's expected finish now and "
            "before, the changeovers the move adds or saves, and how it changes the cost of "
            "lateness and of lost stock sales, naming the orders and SKUs it changes most."
        ),
        "hold_job": (
            "Holds a queued job: its machine skips it, in later ticks too, until you release it. "
            "The planner never releases it, and queues no other job for its orders. The answer "
            "gives what the other jobs gain and what waiting costs."
        ),
        "release_job": (
            "Releases a held job: its machine makes it when its turn in the queue comes. The "
            "answer gives its expected finish and what the other jobs lose."
        ),
        "repair_machine": (
            "Repairs a machine at once, for its repair cost: its health is 100% again, and if it "
            "was broken its jobs go on. The planner has already repaired this tick, as far as "
            "the cash went, the broken machines and the worn ones with no running job."
        ),
        "set_stock_cover": (
            "Sets how many ticks of expected demand the planner keeps in stock for each SKU of a "
            f"family made to stock, from 0 (none) to {MAX_STOCK_COVER}. It takes effect in the "
            "planner's next plan, and stays until you change it again. It works in steps: a SKU "
            f"whose target is under {plain_number(MIN_STOCK_TARGET)} units isn't stocked at all, "
            "and one below its target gets a job of at least the family's largest order. So a "
            "small change may do nothing, and a larger one may queue many jobs at once: the "
            "answer says how many SKUs it stocks, how long a job's units last and what the "
            "planner would queue."
        ),
        "log_issue": (
            "Records, for a person to read, a request these tools can't carry out or a problem "
            "with the plant. It changes nothing."
        ),
    }
